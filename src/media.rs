use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use agl::provider::Message;
use serde_json::{json, Value};

static MEDIA_ROOT: OnceLock<PathBuf> = OnceLock::new();
type Resolver = Arc<dyn Fn(&str) -> String + Send + Sync>;
type ToolHook = Arc<dyn Fn(&str, &str, &Value, &mut String) + Send + Sync>;
type PreToolHook = Arc<dyn Fn(&str, &str, &mut Value) -> Result<(), String> + Send + Sync>;
type Registrar = Arc<dyn Fn(&str, &str) + Send + Sync>;
static RESOLVER: OnceLock<Resolver> = OnceLock::new();
static TOOL_HOOK: OnceLock<ToolHook> = OnceLock::new();
static PRE_TOOL_HOOK: OnceLock<PreToolHook> = OnceLock::new();
static REGISTRAR: OnceLock<Registrar> = OnceLock::new();

thread_local! {
    static CURRENT_SESSION: RefCell<Option<String>> = RefCell::new(None);
}

pub fn set_media_root(dir: PathBuf) {
    let _ = MEDIA_ROOT.set(dir);
}

pub fn media_root() -> Option<&'static Path> {
    MEDIA_ROOT.get().map(|p| p.as_path())
}

pub fn set_namespace_resolver(f: Resolver) {
    let _ = RESOLVER.set(f);
}

pub fn set_tool_hook(f: ToolHook) {
    let _ = TOOL_HOOK.set(f);
}

pub fn set_pre_tool_hook(f: PreToolHook) {
    let _ = PRE_TOOL_HOOK.set(f);
}

pub fn set_artifact_registrar(f: Registrar) {
    let _ = REGISTRAR.set(f);
}

pub fn with_session<T>(session: &str, f: impl FnOnce() -> T) -> T {
    let prev = CURRENT_SESSION.with(|cell| cell.borrow_mut().replace(session.to_string()));
    let out = f();
    CURRENT_SESSION.with(|cell| *cell.borrow_mut() = prev);
    out
}

pub fn post_tool(session: &str, tool: &str, args: &Value, text: &mut String) {
    if let Some(hook) = TOOL_HOOK.get() {
        hook(session, tool, args, text);
    }
}

/// Pre-dispatch hook: may rewrite args, or return Err(text) to reject the
/// call — the Err text becomes the tool result without invoking the server.
pub fn pre_tool(session: &str, tool: &str, args: &mut Value) -> Result<(), String> {
    match PRE_TOOL_HOOK.get() {
        Some(hook) => hook(session, tool, args),
        None => Ok(()),
    }
}

fn current_ns() -> Option<String> {
    CURRENT_SESSION
        .with(|cell| cell.borrow().clone())
        .map(|session| match RESOLVER.get() {
            Some(r) => r(&session),
            None => session,
        })
        .filter(|s| !s.trim().is_empty())
}

const MAX_MEDIA_BYTES: usize = 20 * 1024 * 1024;

pub fn save_media_bytes(data: &[u8], ext: &str) -> Option<String> {
    let root = media_root()?;
    let session = CURRENT_SESSION.with(|cell| cell.borrow().clone()).unwrap_or_default();
    let rel = write_media_file(root, data, ext, current_ns().as_deref())?;
    if !session.is_empty() {
        if let Some(reg) = REGISTRAR.get() {
            reg(&session, &rel);
        }
    }
    Some(rel)
}

fn write_media_file(root: &Path, data: &[u8], ext: &str, ns: Option<&str>) -> Option<String> {
    if data.len() > MAX_MEDIA_BYTES {
        return None;
    }
    let ext = sanitize_ext(ext);
    let dir = match ns {
        Some(ns) if !ns.is_empty() && !ns.contains('/') && !ns.contains('\\') && ns != "." && ns != ".." => root.join(ns),
        _ => root.to_path_buf(),
    };
    std::fs::create_dir_all(&dir).ok()?;
    let prefix = if matches!(ext.as_str(), "png" | "jpg" | "webp" | "gif") { "screenshot" } else { "media" };
    let name = format!("{prefix}-{}.{}", rand_hex(4), ext);
    let tmp = dir.join(format!(".{name}.tmp-{}", std::process::id()));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp).ok()?;
        if f.write_all(data).and_then(|_| f.sync_all()).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return None;
        }
    }
    std::fs::rename(&tmp, dir.join(&name)).ok()?;
    Some(match ns {
        Some(ns) if !ns.is_empty() => format!("{ns}/{name}"),
        _ => name,
    })
}

fn sanitize_ext(ext: &str) -> String {
    let mut out = String::new();
    for c in ext.chars() {
        if !c.is_ascii_alphanumeric() {
            return "bin".into();
        }
        if out.len() >= 10 {
            return "bin".into();
        }
        out.push(c.to_ascii_lowercase());
    }
    if out.is_empty() { "bin".into() } else { out }
}

fn rand_hex(bytes: usize) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    let mut x = t
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(n.wrapping_mul(1_442_695_040_888_963_407));
    let mut out = String::new();
    for _ in 0..bytes {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push_str(&format!("{:02x}", (x >> 24) as u8));
    }
    out
}

pub fn with_images(project_root: &Path, msg: Message) -> Message {
    if msg.role != "user" && msg.role != "tool" {
        return msg;
    }
    let Some(Value::String(text)) = msg.content.as_ref() else {
        return msg;
    };
    if !text.contains("![") {
        return msg;
    }
    let media_root = crate::db::data_dir(project_root).join("artifacts");
    let mut parts: Vec<Value> = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(start) = rest.find("![") {
        let (head, tail) = rest.split_at(start);
        let Some(close) = tail.find(')') else {
            clean.push_str(rest);
            break;
        };
        let ref_text = &tail[..=close];
        let url = ref_text
            .split_once("](")
            .map(|(_, u)| u.trim_end_matches(')'))
            .unwrap_or("");
        let rel = if url.starts_with("/media/") {
            Some(url.trim_start_matches("/media/"))
        } else if url.starts_with("/artifacts/") {
            Some(url.trim_start_matches("/artifacts/"))
        } else {
            None
        };
        if let Some(rel) = rel {
            match image_part(&media_root, rel) {
                Some(part) => {
                    parts.push(part);
                    clean.push_str(head);
                    clean.push_str("[attached image]");
                }
                None => {
                    clean.push_str(head);
                    clean.push_str(ref_text);
                }
            }
        } else {
            clean.push_str(head);
            clean.push_str(ref_text);
        }
        rest = &tail[close + 1..];
    }
    clean.push_str(rest);

    if parts.is_empty() {
        return msg;
    }
    let mut out = vec![json!({ "type": "text", "text": clean })];
    out.extend(parts);
    Message {
        role: msg.role,
        content: Some(Value::Array(out)),
        tool_calls: msg.tool_calls,
        tool_call_id: msg.tool_call_id,
        reasoning_content: msg.reasoning_content,
    }
}

fn image_part(media_root: &Path, file: &str) -> Option<Value> {
    let file = file.trim_start_matches('/');
    if file.is_empty() || file.contains('\\') || file.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..") {
        return None;
    }
    let bytes = std::fs::read(media_root.join(file)).ok().or_else(|| {
        if file.contains('/') {
            return None;
        }
        let rd = std::fs::read_dir(media_root).ok()?;
        for entry in rd.flatten() {
            if entry.path().is_dir() {
                if let Ok(b) = std::fs::read(entry.path().join(file)) {
                    return Some(b);
                }
            }
        }
        None
    })?;
    let mime = match file.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "application/octet-stream",
    };
    use base64::Engine as _;
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Some(json!({
        "type": "image_url",
        "image_url": { "url": format!("data:{mime};base64,{encoded}") },
    }))
}
