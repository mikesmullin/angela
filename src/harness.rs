use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agl::agent::{Agent, Factory};
use agl::agent::TurnEvent;
use agl::provider::{Channel, Message};
use serde_json::{json, Value};

use crate::agent_loader::AgentDef;
use crate::allowlist;
use crate::mcp::McpServer;
use crate::mcp_presets;
use crate::approvals::Approvals;
use crate::cancel::{self, Cancel, Cancels, Ran};
use crate::conv_store::ConvStore;
use crate::session_store::{ContextItem, NewEvent, NewSession};

const TOOL_TIMEOUT: Duration = Duration::from_secs(120);
const VIDEO_TRANSCRIPT_TIMEOUT: Duration = Duration::from_secs(2 * 60 * 60 + 60);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Default)]
pub struct TabEntry {
    pub session_id: String,
    pub agent: Option<String>,
    pub model: String,
    pub last_prompt_tokens: Option<u64>,
    pub last_total_tokens: Option<u64>,
}

#[derive(Default)]
pub struct LiveTabs {
    map: Mutex<HashMap<String, TabEntry>>,
}

impl LiveTabs {
    pub fn get(&self, tab_id: &str) -> Option<TabEntry> {
        self.map.lock().unwrap().get(tab_id).cloned()
    }

    pub fn set(&self, tab_id: &str, entry: TabEntry) {
        self.map.lock().unwrap().insert(tab_id.to_string(), entry);
    }

    pub fn clear(&self, tab_id: &str) -> Option<TabEntry> {
        self.map.lock().unwrap().remove(tab_id)
    }

    pub fn forget_session(&self, session_id: &str) {
        self.map
            .lock()
            .unwrap()
            .retain(|_, e| e.session_id != session_id);
    }
}

pub const STOPPED_NOTICE: &str = "Stopped.";

struct Armed<'a> {
    cancels: &'a Cancels,
    session: String,
    switch: Arc<Cancel>,
}

impl<'a> Armed<'a> {
    fn new(cancels: &'a Cancels, session: &str) -> Self {
        Armed {
            cancels,
            session: session.to_string(),
            switch: cancels.begin(session),
        }
    }

    fn stopped(&self) -> bool {
        self.switch.stopped()
    }
}

impl Drop for Armed<'_> {
    fn drop(&mut self) {
        self.cancels.finish(&self.session, &self.switch);
    }
}

#[derive(Default)]
pub struct McpPool {
    servers: Mutex<HashMap<String, Result<Arc<McpServer>, String>>>,
}

impl McpPool {
    fn get_or_connect<F>(&self, name: &str, stop: &Cancel, connect: F) -> Result<Arc<McpServer>, String>
    where F: FnOnce() -> Result<Arc<McpServer>, String> {
        let mut servers = loop {
            if stop.stopped() { return Err("stopped".into()); }
            match self.servers.try_lock() {
                Ok(guard) => break guard,
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(50)),
                Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
            }
        };
        if let Some(result) = servers.get(name) {
            if result.as_ref().map(|server| server.is_running()).unwrap_or(true) {
                return result.clone();
            }
            servers.remove(name);
        }
        let result = connect();
        if !stop.stopped() { servers.insert(name.to_string(), result.clone()); }
        result
    }
    pub fn ensure(
        &self,
        names: &[String],
        file_root: &std::path::Path,
    ) -> (Vec<Arc<McpServer>>, Vec<String>) {
        self.ensure_cancellable(names, file_root, &Cancel::never())
    }

    fn ensure_cancellable(&self, names: &[String], file_root: &std::path::Path, stop: &Cancel) -> (Vec<Arc<McpServer>>, Vec<String>) {
        let mut out = Vec::new();
        let mut errors = Vec::new();
        for name in names {
            if stop.stopped() { break; }
            if name == crate::chat_tools::PREFIX { continue; }
            if name == SANDBOX_SERVER {
                errors.push(format!(
                    "agent lists `{SANDBOX_SERVER}` but runs on the host — set its isolation to 'sandbox' or remove it from the MCP servers"
                ));
                continue;
            }
            let result = self.get_or_connect(
                &format!("{name}::{}", file_root.display()),
                stop, || {
                    let spec = mcp_presets::preset(name, file_root)
                        .ok_or_else(|| format!("unknown or uninstalled MCP preset `{name}`"))?;
                    McpServer::connect_cancellable(&spec, CONNECT_TIMEOUT, stop)
                        .map_err(|e| format!("MCP `{name}`: {e}"))
                },
            );
            match result {
                Ok(srv) => out.push(srv),
                Err(e) => errors.push(e),
            }
        }
        (out, errors)
    }

    pub fn ensure_in_sandbox(
        &self,
        names: &[String],
        file_root: &std::path::Path,
        sandbox: &str,
    ) -> (Vec<Arc<McpServer>>, Vec<String>) {
        self.ensure_in_sandbox_cancellable(names, file_root, sandbox, &Cancel::never())
    }

    fn ensure_in_sandbox_cancellable(&self, names: &[String], file_root: &std::path::Path, sandbox: &str, stop: &Cancel) -> (Vec<Arc<McpServer>>, Vec<String>) {
        if sandbox.trim().is_empty() {
            return self.ensure_cancellable(names, file_root, stop);
        }
        let (mut out, mut errors) = (Vec::new(), Vec::new());
        for name in names {
            if stop.stopped() { break; }
            if name == crate::chat_tools::PREFIX || name == SANDBOX_SERVER { continue; }
            if stop.stopped() { break; }
            let result = self.get_or_connect(
                &format!("{name}:sandbox:{sandbox}"),
                stop,
                || {
                    let guest = crate::mcp_presets::preset_sandbox(name, file_root)
                        .or_else(|| crate::mcp_presets::preset(name, file_root))
                        .ok_or_else(|| format!("unknown or uninstalled MCP preset `{name}`"))?;
                    let spec = crate::sandbox::exec_spec(sandbox, &guest)?;
                    McpServer::connect_cancellable(&spec, CONNECT_TIMEOUT, stop)
                        .map_err(|e| format!("MCP `{name}` (in sandbox {sandbox}): {e}"))
                },
            );
            match result {
                Ok(srv) => out.push(srv),
                Err(e) => errors.push(e),
            }
        }
        if stop.stopped() { return (out, errors); }

        if names.iter().any(|n| n == SANDBOX_SERVER) {
            let url = sandbox_rpc_url(sandbox);
            match self.get_or_connect(&format!("sandbox:{sandbox}"), stop, || {
                crate::mcp::connect_http_cancellable(SANDBOX_SERVER, &url, CONNECT_TIMEOUT, stop)
                    .map_err(|e| format!("sandbox `{sandbox}`: {e}"))
            }) {
                Ok(srv) => out.push(srv),
                Err(e) => errors.push(format!(
                    "{e} — this conversation is assigned to that sandbox, so its file \
                     and shell tools are unavailable. They have NOT fallen back to this \
                     machine."
                )),
            }
        }
        (out, errors)
    }

    pub fn shutdown(&self) {
        for (_, s) in self.servers.lock().unwrap().drain() {
            if let Ok(s) = s { s.close(); }
        }
    }

    fn name_prefixes(name: &str) -> (String, String) {
        (format!("{name}::"), format!("{name}:"))
    }

    /// True when the pool holds a live connection for this server name —
    /// under any root (`{name}::<root>`) or sandbox (`{name}:sandbox:<x>`).
    pub fn is_connected(&self, name: &str) -> bool {
        let (host, sandbox) = Self::name_prefixes(name);
        self.servers
            .lock()
            .unwrap()
            .iter()
            .any(|(key, result)| {
                (key.starts_with(&host) || key.starts_with(&sandbox))
                    && result.as_ref().map(|s| s.is_running()).unwrap_or(false)
            })
    }

    /// Return a running pooled connection for this preset, if one exists.
    pub fn connected_server(&self, name: &str) -> Option<Arc<McpServer>> {
        let (host, sandbox) = Self::name_prefixes(name);
        self.servers
            .lock()
            .unwrap()
            .iter()
            .find_map(|(key, result)| {
                if (key.starts_with(&host) || key.starts_with(&sandbox))
                    && result.as_ref().map(|s| s.is_running()).unwrap_or(false)
                {
                    result.as_ref().ok().cloned()
                } else {
                    None
                }
            })
    }

    /// Close and drop every pooled connection for this server name.
    /// Returns how many were closed.
    pub fn disconnect(&self, name: &str) -> usize {
        let (host, sandbox) = Self::name_prefixes(name);
        let mut servers = self.servers.lock().unwrap();
        let keys: Vec<String> = servers
            .keys()
            .filter(|k| k.starts_with(&host) || k.starts_with(&sandbox))
            .cloned()
            .collect();
        let mut closed = 0;
        for key in keys {
            if let Some(result) = servers.remove(&key) {
                if let Ok(s) = result {
                    s.close();
                    closed += 1;
                }
            }
        }
        closed
    }

    /// Connect (or reuse) the host-pool connection for a preset name.
    pub fn connect_preset(
        &self,
        name: &str,
        file_root: &std::path::Path,
    ) -> Result<(), String> {
        self.get_or_connect(
            &format!("{name}::{}", file_root.display()),
            &Cancel::never(),
            || {
                let spec = mcp_presets::preset(name, file_root)
                    .ok_or_else(|| format!("unknown or uninstalled MCP preset `{name}`"))?;
                McpServer::connect(&spec, CONNECT_TIMEOUT)
                    .map_err(|e| format!("MCP `{name}`: {e}"))
            },
        )
        .map(|_| ())
    }
}

fn file_root_for(store: &ConvStore, session_id: &str, project_root: &std::path::Path) -> std::path::PathBuf {
    let root = store
        .effective_session(session_id)
        .and_then(|m| m.get("effective").cloned())
        .and_then(|m| m.get("workspaceRoot").and_then(Value::as_str).map(String::from));
    match root {
        Some(r) if !r.trim().is_empty() => {
            let p = std::path::PathBuf::from(&r);
            if p.is_absolute() && p.is_dir() {
                return p;
            }
            project_root.to_path_buf()
        }
        _ => project_root.to_path_buf(),
    }
}

pub const SANDBOX_SERVER: &str = "sandbox";

pub const SANDBOX_MOUNT: &str = "/work";

fn sandbox_rpc_url(sandbox: &str) -> String {
    let host = std::env::var("SBOX_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let port = std::env::var("SBOX_PORT").unwrap_or_else(|_| "3000".into());
    format!("http://{host}:{port}/api/orchestration/sandboxes/{sandbox}/exec/rpc")
}

pub const DEFAULT_MODEL: &str = "llama-server:default";

/// Default model ref: the catalog `default` when aigw is configured (PLAN
/// Phase 4.17 — the catalog is the single source), else the legacy constant.
fn default_model(app: &crate::serve::AppState) -> String {
    app.aigw
        .as_ref()
        .and_then(|a| a.default_model())
        .filter(|m| !m.trim().is_empty() && m != "default")
        .unwrap_or_else(|| DEFAULT_MODEL.to_string())
}

/// The model ref a turn runs as when nothing selected one: in gateway
/// mode the literal `default` — aigw resolves it per request (the running
/// llm preset wins), so chat never substitutes a concrete preset here.
fn default_turn_model(app: &crate::serve::AppState) -> String {
    if app.aigw.is_some() {
        return "default".to_string();
    }
    default_model(app)
}

/// Normalize a model ref in gateway mode: empty, `default`, and the legacy
/// `llama-server:default` sentinel all pass through as the literal
/// `default` — mapping it to a concrete preset is aigw's job, not chat's.
fn normalize_ref(app: &crate::serve::AppState, m: String) -> String {
    if app.aigw.is_none() {
        return m;
    }
    let t = m.trim();
    if t.is_empty() || t == "default" || t == DEFAULT_MODEL || t == "local-server:default" {
        return "default".to_string();
    }
    m
}

fn first_llm_model(app: &crate::serve::AppState, def: &AgentDef) -> Option<String> {
    let aigw = app.aigw.as_ref()?;
    let st = aigw.state()?;
    let presets = st.get("presets")?.as_array()?;
    for dep in &def.models {
        let reference = dep.reference.trim();
        if reference.is_empty() {
            continue;
        }
        let alias = reference.strip_prefix("local:").unwrap_or(reference);
        if let Some(p) = presets
            .iter()
            .find(|p| p.get("alias").and_then(Value::as_str) == Some(alias))
        {
            if p.get("llm").and_then(Value::as_bool) == Some(true) {
                return Some(reference.to_string());
            }
        }
    }
    None
}

/// The refs a turn may use — the completion model plus every dep's ref and
/// fallbacks. aigw's retention gate protects the presets an active turn
/// lists (PLAN Phase 3.13 layer 3).
fn turn_models(model: &str, deps: &[crate::agent_loader::ModelDep]) -> Vec<String> {
    let mut out = vec![model.to_string()];
    for d in deps {
        for r in std::iter::once(&d.reference).chain(d.fallbacks.iter()) {
            if !out.iter().any(|x| x == r) {
                out.push(r.clone());
            }
        }
    }
    out
}

/// Completion preference chain: the matching dep's chain (reference +
/// fallbacks — what aigw should honor under turn affinity), else the bare
/// ref.
fn completion_prefs(def: &AgentDef, model: &str) -> Vec<String> {
    def.models
        .iter()
        .find(|d| d.reference == model)
        .map(|d| d.prefs())
        .unwrap_or_else(|| vec![model.to_string()])
}

/// Gateway factory extras: aigw proxy URL + CA + api key (https only — agl
/// refuses https without one) + the metadata headers (PLAN Phase 3.12).
/// `None` in legacy mode.
fn gateway_factory(
    app: &crate::serve::AppState,
    session: &str,
    turn: &str,
    agent: &str,
    prefs: &[String],
) -> Option<(String, Option<String>, Option<String>, Vec<(String, String)>)> {
    let aigw = app.aigw.as_ref()?;
    let headers = vec![
        ("x-aigw-session".to_string(), session.to_string()),
        ("x-aigw-turn".to_string(), turn.to_string()),
        ("x-aigw-agent".to_string(), agent.to_string()),
        ("x-aigw-model".to_string(), prefs.join("|")),
    ];
    let key = aigw
        .url()
        .starts_with("https")
        .then(|| aigw.api_key().to_string());
    Some((
        aigw.url().to_string(),
        aigw.ca_file().map(String::from),
        key,
        headers,
    ))
}

/// True when this item should hold dispatch: a local dep is not up, starting
/// it would displace a running preset (the port-sharing convention for
/// VRAM-exclusive models), and another session's queue head is fully
/// servable. Running models drain first; swaps happen only when no runnable
/// item remains (PLAN Phase 4.18 drain-then-swap).
pub fn swap_hold(
    store: &ConvStore,
    gw: &crate::aigw::Aigw,
    session_id: &str,
    deps: &[crate::agent_loader::ModelDep],
) -> bool {
    let aliases = crate::agent_loader::local_dep_aliases(deps);
    if aliases.is_empty() || aliases.iter().all(|a| gw.is_ready(a)) {
        return false;
    }
    if !gw.would_displace(&aliases) {
        return false;
    }
    other_head_servable(store, gw, session_id)
}

/// True when another session's queue head has all its local deps up (it is
/// servable without a start/swap). `queue_all()` is ordered by
/// (conversation, seq), so the first row per session is that head.
/// Gateway ordering internals — exposed for integration tests.
pub fn other_head_servable(store: &ConvStore, gw: &crate::aigw::Aigw, own: &str) -> bool {
    let agents = store.agents();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for row in store.queue_all() {
        let Some(sid) = row.get("sessionId").and_then(Value::as_str) else {
            continue;
        };
        if sid == own || !seen.insert(sid.to_string()) {
            continue;
        }
        let def = row
            .get("agent")
            .and_then(Value::as_str)
            .and_then(|n| agents.get(n));
        let mut deps = def.as_ref().map(|d| d.models.clone()).unwrap_or_default();
        // The turn's actual model (an explicit override, else the agent's
        // default) is the dep that has to be started — not just the agent's
        // `models` list, which is usually empty.
        let primary = row.get("model").and_then(Value::as_str).unwrap_or("").trim();
        let model = if primary.is_empty() {
            def.as_ref().map(|d| d.model.clone()).unwrap_or_default()
        } else {
            primary.to_string()
        };
        if !model.is_empty() {
            deps = crate::agent_loader::with_model_dep(&model, &deps);
        }
        let aliases = crate::agent_loader::local_dep_aliases(&deps);
        if aliases.iter().all(|a| gw.is_ready(a)) {
            return true;
        }
    }
    false
}

/// Union of the dep lists of a round's agent participants — what the queued
/// round item needs across all its responders.
fn round_deps(
    store: &ConvStore,
    conv: &str,
    def: &AgentDef,
    only: Option<i64>,
) -> Vec<crate::agent_loader::ModelDep> {
    let agents = store.agents();
    let mut out: Vec<crate::agent_loader::ModelDep> = Vec::new();
    for me in store.agent_participants(conv) {
        if only.is_some_and(|pid| me.id != pid) {
            continue;
        }
        let pdef = me
            .agent_name
            .as_deref()
            .and_then(|n| agents.get(n))
            .unwrap_or_else(|| def.clone());
        let model = if pdef.model.trim().is_empty() {
            def.model.trim()
        } else {
            pdef.model.trim()
        };
        for d in crate::agent_loader::with_model_dep(model, &pdef.models) {
            if !out.iter().any(|x| x.reference == d.reference) {
                out.push(d);
            }
        }
    }
    out
}

pub struct TurnRequest {
    pub tab_id: String,
    pub content: String,
    pub agent: Option<String>,
    pub model: Option<String>,
    pub new_session: bool,
    pub session_id: Option<String>,
    pub from: Option<String>,
    pub reply_to: Option<String>,
    pub direct_reply: bool,
    pub direct_reply_to: Option<String>,
}

struct DirectReply {
    participant: Option<i64>,
    context: Vec<Message>,
    tool_acl: Option<String>,
    model: Option<String>,
    system: Option<String>,
}

fn direct_reply(store: &ConvStore, req: &TurnRequest) -> Option<DirectReply> {
    if !req.direct_reply {
        return None;
    }
    let target = req
        .direct_reply_to
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())?
        .to_string();
    let chain = store.chain_through(&target);
    let node = chain.last()?;
    if node.id != target {
        return None;
    }
    let participant = node.participant_id;
    let context: Vec<Message> = crate::session_store::context_items_from_events(
        store.events_through(&target),
    )
    .iter()
    .filter(|item| item.visible)
    .filter_map(|item| item_to_message(item))
    .collect();
    let system = chain.iter().rev().find(|n| {
        n.kind == "system"
            && participant.map_or(true, |pid| n.participant_id == Some(pid))
    });
    let field = |k: &str| {
        system
            .and_then(|n| n.payload.get(k))
            .and_then(|v| v.as_str())
            .map(String::from)
            .filter(|s| !s.trim().is_empty())
    };
    Some(DirectReply {
        participant,
        context,
        tool_acl: field("toolAcl"),
        model: field("model"),
        system: field("content"),
    })
}

fn tool_access_for(def: &AgentDef, acl: Option<&str>) -> Option<(Vec<String>, String)> {
    match acl.filter(|a| !a.trim().is_empty()) {
        Some(text) => tool_access(&AgentDef {
            aliases: text.to_string(),
            ..Default::default()
        }),
        None => tool_access(def),
    }
}

#[derive(Debug)]
pub enum TurnError {
    EmptyContent,
    Store(String),
    Agent(String),
    Stopped,
}

impl std::fmt::Display for TurnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TurnError::EmptyContent => write!(f, "empty content"),
            TurnError::Store(m) => write!(f, "session store: {m}"),
            TurnError::Agent(m) => write!(f, "{m}"),
            TurnError::Stopped => write!(f, "stopped"),
        }
    }
}

fn apply_pending_labels(store: &ConvStore, conv: &str, node_id: &str) {
    if node_id.is_empty() {
        return;
    }
    while let Some(label) = crate::chat_tools::take_pending_label(conv) {
        store.set_label(conv, node_id, &label);
    }
}

fn process_pending_goto(
    app: &Arc<crate::serve::AppState>,
    store: &ConvStore,
    conv: &str,
    agent: &str,
    model: &str,
) {
    let Some(pending) = crate::chat_tools::take_pending_goto(conv) else {
        return;
    };
    let Some(target) = store.label_target(conv, &pending.label) else {
        return;
    };
    let old_path = store.path(conv);
    let new_path = store.chain_through(&target);
    let common = old_path
        .iter()
        .zip(new_path.iter())
        .take_while(|(a, b)| a.id == b.id)
        .count();
    let abandoned = &old_path[common..];

    let mut note = pending.note.trim().to_string();
    if note.is_empty() {
        note = format!(
            "Continue from the \"{}\" checkpoint. The conversation was just rewound here by the goto tool; turns after the checkpoint are no longer in your context.",
            pending.label
        );
    }
    if pending.summarize {
        let mut lines: Vec<String> = Vec::new();
        for node in abandoned {
            if !node.visible {
                continue;
            }
            let text = match node.kind.as_str() {
                "context_window" => {
                    let role = node.role.as_deref().unwrap_or("");
                    if role != "user" && role != "assistant" {
                        continue;
                    }
                    node.content.clone().unwrap_or_default()
                }
                "tool_call" => node
                    .payload
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|name| format!("[tool call: {name}]"))
                    .unwrap_or_default(),
                _ => continue,
            };
            let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !flat.is_empty() {
                lines.push(flat.chars().take(300).collect());
            }
        }
        if !lines.is_empty() {
            let summary = lines.join(" / ");
            let summary = if summary.chars().count() > 1200 {
                format!("{}…", summary.chars().take(1200).collect::<String>())
            } else {
                summary
            };
            note = format!("Summary of the abandoned turns: {summary}\n\n{note}");
        }
    }
    if !store.set_cursor(conv, Some(&target)) {
        return;
    }
    if let Some(send) = app.prompt_sender.clone() {
        send(conv, note, agent.to_string(), model.to_string());
    }
}

fn item_to_message(item: &ContextItem) -> Option<Message> {
    match item.role.as_str() {
        "user" | "assistant" if item.tool_calls.is_none() => Some(Message::text(
            &item.role,
            item.content.clone(),
        )),
        "assistant" => {
            let calls = serde_json::from_value(item.tool_calls.clone()?).ok()?;
            Some(Message {
                role: "assistant".into(),
                content: Some(Value::String(item.content.clone())),
                tool_calls: Some(calls),
                tool_call_id: None,
                reasoning_content: None,
            })
        }
        "tool" => Some(Message::tool_result(
            item.tool_call_id.clone()?,
            item.content.clone(),
        )),
        _ => None,
    }
}

pub fn resolve_session(
    store: &ConvStore,
    tabs: &LiveTabs,
    req: &TurnRequest,
) -> Result<String, TurnError> {
    if !req.new_session {
        if let Some(sid) = req.session_id.as_deref().filter(|s| !s.is_empty()) {
            if store.load(sid).is_some() {
                return Ok(sid.to_string());
            }
        }
        if let Some(entry) = tabs.get(&req.tab_id) {
            if store.load(&entry.session_id).is_some() {
                return Ok(entry.session_id);
            }
        }
    }
    let state = store
        .create(NewSession {
            agent: req.agent.clone(),
            model: Some(req.model.clone().unwrap_or_else(|| DEFAULT_MODEL.into())),
            ..Default::default()
        })
        .map_err(|e| TurnError::Store(e.to_string()))?;
    Ok(state["id"].as_str().unwrap_or_default().to_string())
}

pub fn title_from_first_message(store: &ConvStore, session_id: &str, content: &str) {
    let Some(state) = store.load(session_id) else {
        return;
    };
    let has_title = state
        .get("title")
        .map(crate::session_store::js_truthy)
        .unwrap_or(false);
    if has_title {
        return;
    }
    let chars: Vec<char> = content.chars().collect();
    let title = if chars.len() > 64 {
        format!("{}…", chars[..64].iter().collect::<String>())
    } else {
        content.to_string()
    };
    let mut patch = serde_json::Map::new();
    patch.insert("title".into(), json!(title));
    store.update_meta(session_id, patch);
}

fn tool_aliases_for(def: &AgentDef, servers: &[Arc<McpServer>]) -> HashMap<String, String> {
    let mut aliases = def.tool_aliases();
    if aliases.is_empty() {
        return aliases;
    }
    let mut reserved: HashMap<String, ()> = HashMap::new();
    for srv in servers {
        for tool in &srv.tools {
            reserved.insert(mcp_presets::prefixed_tool_name(&srv.name, &tool.name), ());
        }
    }
    for name in crate::chat_tools::names() {
        reserved.insert(name, ());
    }
    reserved.insert(crate::codemode::TOOL_NAME.to_string(), ());
    aliases.retain(|_real, alias| !reserved.contains_key(alias));
    aliases
}

fn tool_access(def: &AgentDef) -> Option<(Vec<String>, String)> {
    let acl = def.tool_acl()?;
    Some((
        crate::agent_loader::acl_included(&acl),
        crate::agent_loader::acl_allowlist(&acl),
    ))
}

fn allow_text_includes(text: &str, name: &str) -> bool {
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix(crate::agent_loader::ACL_ASK_MARKER) {
            let rest = rest.trim();
            if !rest.is_empty() && crate::allowlist::matches_tool(rest, name) {
                return true;
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        if crate::allowlist::matches_tool(line, name) {
            return true;
        }
    }
    false
}

fn tool_filter(
    allow_text: &str,
    enabled: Option<&Vec<String>>,
    aliases: Option<&HashMap<String, String>>,
) -> std::sync::Arc<dyn Fn(&str) -> bool + Send + Sync> {
    let text = allow_text.to_string();
    let included = enabled.cloned();
    let reverse: HashMap<String, String> = aliases
        .map(|m| m.iter().map(|(real, alias)| (alias.clone(), real.clone())).collect())
        .unwrap_or_default();
    std::sync::Arc::new(move |name: &str| {
        let real = reverse.get(name).map(String::as_str).unwrap_or(name);
        let text_allows = allow_text_includes(&text, real);
        match &included {
            Some(list) => list.iter().any(|entry| entry == real || entry == name) || text_allows,
            None => text_allows,
        }
    })
}

pub(crate) fn prune_tools(
    agent: &mut Agent,
    allow_text: &str,
    enabled: Option<&Vec<String>>,
    aliases: Option<&HashMap<String, String>>,
) {
    if enabled.is_none() && allow_text.trim().is_empty() {
        return;
    }
    let filter = tool_filter(allow_text, enabled, aliases);
    agent.tools.retain(|name, _| filter(name));
}

fn install_tool_list_filter(
    agent: &mut Agent,
    allow_text: &str,
    enabled: Option<&Vec<String>>,
    aliases: Option<&HashMap<String, String>>,
) {
    if enabled.is_none() && allow_text.trim().is_empty() {
        return;
    }
    let filter = tool_filter(allow_text, enabled, aliases);
    agent.tools.retain(|name, _| filter(name));
    agent.tool_list_filter = Some(filter);
}

pub fn register_tools(
    agent: &mut Agent,
    servers: &[Arc<McpServer>],
    enabled: Option<&Vec<String>>,
    allow_text: &str,
    session: &str,
    approvals: Arc<Approvals>,
    stop: Arc<Cancel>,
    aliases: Option<&HashMap<String, String>>,
) -> usize {
    let allow_text = allow_text.to_string();
    let mut n = 0;
    for srv in servers {
        for tool in &srv.tools {
            let real = mcp_presets::prefixed_tool_name(&srv.name, &tool.name);
            let name = crate::agent_loader::resolve_display(agent, aliases, &real);
            if let Some(list) = enabled {
                if !list.iter().any(|e| e == &real || e == &name || e == &tool.name) {
                    continue;
                }
            }
            let (props, required) = crate::mcp::schema_parts(&tool.input_schema);
            let srv = Arc::clone(srv);
            let remote = tool.name.clone();
            let gate_name = real.clone();
            let display_name = name.clone();
            let allow_text = allow_text.clone();
            let approvals = Arc::clone(&approvals);
            let stop = Arc::clone(&stop);
            let session = session.to_string();
            let ok = agent.tool(
                &name,
                &tool.description,
                props,
                required,
                move |args: &Value| {
                    if stop.stopped() { return Ok("stopped".into()); }
                    let mut args = args.clone();
                    if let Err(text) = crate::media::pre_tool(&session, &gate_name, &mut args) {
                        return Ok(text);
                    }
                    let cmd = allowlist::command_line(&gate_name, &args);
                    if !allowlist::is_allowed(&allow_text, &gate_name, &cmd)
                        && !approvals.pinned(&session, &gate_name, &cmd)
                    {
                        let decision = approvals.ask_cancellable(&session, &gate_name, &cmd, &args, &stop);
                        if !decision.allowed() {
                            return Ok(format!(
                                "denied: `{display_name}`{} was not approved by the user. \
                                 Do not try it again — use a permitted tool, or explain \
                                 what you needed it for.",
                                if cmd.is_empty() {
                                    String::new()
                                } else {
                                    format!(" with `{cmd}`")
                                }
                            ));
                        }
                    }
                    if stop.stopped() { return Ok("stopped".into()); }
                    let timeout = if gate_name == "video_transcribe__transcript" {
                        VIDEO_TRANSCRIPT_TIMEOUT
                    } else {
                        TOOL_TIMEOUT
                    };
                    let result = crate::media::with_session(&session, || {
                        srv.call_tool_cancellable(&remote, &args, timeout, &stop)
                    });
                    match result {
                        Ok(mut text) => {
                            crate::media::post_tool(&session, &gate_name, &args, &mut text);
                            Ok(text)
                        }
                        Err(e) => Ok(format!("error: {e}")),
                    }
                },
            );
            if ok.is_ok() {
                n += 1;
            }
        }
    }
    n
}

fn turn_reasoning(def: &AgentDef) -> Option<String> {
    Some(def.reasoning_effort.clone()).filter(|s| !s.trim().is_empty())
}

pub fn build_agent(
    store: &ConvStore,
    session_id: &str,
    model: &str,
    system_prompt: Option<String>,
) -> Result<Agent, TurnError> {
    let agent = Agent::factory(Factory {
        model: Some(model.to_string()),
        system_prompt,
        retain_history: Some(true),
        parallel_tools: Some(true),
        ..Default::default()
    })
    .map_err(|e| TurnError::Agent(e.to_string()))?;

    for item in store.build_context_window_items(session_id) {
        if !item.visible {
            continue;
        }
        if let Some(msg) = item_to_message(&item) {
            agent.push_context(crate::media::with_images(&store.project_root, msg));
        }
    }
    Ok(agent)
}

#[derive(Debug, Clone)]
pub struct TurnMark {
    pub id: String,
    pub handle: String,
    pub participant: Option<i64>,
    pub round: i64,
}

#[derive(Default)]
struct Said {
    reasoning: String,
    reasoning_since: Option<std::time::Instant>,
    content: String,
    participant: Option<i64>,
}

impl Said {
    fn new(participant: Option<i64>) -> Self {
        Said { participant, ..Default::default() }
    }

    fn note_reasoning(&mut self, text: &str) {
        if self.reasoning_since.is_none() {
            self.reasoning_since = Some(std::time::Instant::now());
        }
        self.reasoning.push_str(text);
    }

    fn card(&self, kind: &str, text: &str, event_id: &str, mark: &TurnMark) -> Value {
        let mut card = json!({
            "kind": kind, "text": text, "eventId": event_id,
            "turn": mark.id, "handle": mark.handle, "visible": true,
        });
        if let Some(pid) = self.participant {
            card["participantId"] = json!(pid);
        }
        json!({ "type": "card", "card": card })
    }

    fn flush_reasoning(&mut self, store: &ConvStore, conv: &str, mark: &TurnMark, emit: &mut dyn FnMut(&Value) -> bool) {
        let text = std::mem::take(&mut self.reasoning);
        if text.trim().is_empty() {
            return;
        }
        let ms = self.reasoning_since.take().map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let mut ev = mark.ev("reasoning", json!({ "text": text }));
        ev.duration_ms = ms;
        if let Ok(w) = store.append_event(conv, ev) {
            let mut card = self.card("reasoning", &text, &w.event_id, mark);
            card["card"]["ts"] = json!(w.ts);
            card["card"]["ms"] = json!(ms);
            emit(&card);
        }
    }

    fn flush_content(&mut self, store: &ConvStore, conv: &str, mark: &TurnMark, emit: &mut dyn FnMut(&Value) -> bool) {
        let text = std::mem::take(&mut self.content);
        if text.trim().is_empty() {
            return;
        }
        if let Ok(w) = store.append_event(
            conv,
            mark.ev("context_window", json!({ "role": "assistant", "content": text })),
        ) {
            let card = self.card("assistant", &text, &w.event_id, mark);
            emit(&card);
        }
    }

    fn flush(&mut self, store: &ConvStore, conv: &str, mark: &TurnMark, emit: &mut dyn FnMut(&Value) -> bool) {
        self.flush_reasoning(store, conv, mark, emit);
        self.flush_content(store, conv, mark, emit);
    }

    fn finish(&mut self, store: &ConvStore, conv: &str, mark: &TurnMark, emit: &mut dyn FnMut(&Value) -> bool) {
        self.flush_reasoning(store, conv, mark, emit);
        self.content.clear();
    }
}

impl TurnMark {
    pub fn new(handle: &str, participant: Option<i64>, round: i64) -> Self {
        TurnMark {
            id: format!("t{}", &crate::session_store::new_event_id_pub()[1..]),
            handle: handle.to_string(),
            participant,
            round,
        }
    }

    fn meta(&self) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        m.insert("turn".into(), json!(self.id));
        if !self.handle.is_empty() {
            m.insert("handle".into(), json!(self.handle));
        }
        m.insert("round".into(), json!(self.round));
        m
    }

    pub fn ev(&self, kind: &str, payload: Value) -> NewEvent {
        NewEvent {
            event_type: kind.into(),
            payload,
            meta: Some(self.meta()),
            speaker: self.participant,
            ..Default::default()
        }
    }

    pub fn ev_with(&self, kind: &str, payload: Value, extra: &[(&str, Value)]) -> NewEvent {
        let mut ev = self.ev(kind, payload);
        let mut meta = ev.meta.take().unwrap_or_default();
        for (k, v) in extra {
            meta.insert((*k).to_string(), v.clone());
        }
        ev.meta = Some(meta);
        ev
    }
}

fn record_prompt(
    store: &ConvStore,
    conv: &str,
    mark: &TurnMark,
    system: &str,
    wire: &str,
    model: &str,
    tool_acl: &str,
    history_turns: usize,
    // Direct (thread) events resume the snapshot as-is: no regenerated
    // system/agent_prompt nodes or cards for this turn.
    skip_regeneration: bool,
    emit: &mut dyn FnMut(&Value) -> bool,
) {
    if skip_regeneration {
        return;
    }
    if !system.trim().is_empty() {
        let mut payload = json!({ "content": system, "bytes": system.len(), "model": model });
        if !tool_acl.trim().is_empty() {
            payload["toolAcl"] = json!(tool_acl);
        }
        let w = store.append_event(conv, mark.ev("system", payload));
        emit(&json!({
            "type": "card",
            "card": { "kind": "system_prompt", "text": system, "bytes": system.len(),
                      "handle": mark.handle, "turn": mark.id, "round": mark.round,
                      "eventId": w.map(|x| x.event_id).unwrap_or_default(),
                      "participantId": mark.participant, "visible": true },
        }));
    }
    let w = store.append_event(
        conv,
        mark.ev(
            "agent_prompt",
            json!({
                "content": wire,
                "bytes": wire.len(),
                "model": model,
                "historyTurns": history_turns,
            }),
        ),
    );
    emit(&json!({
        "type": "card",
        "card": { "kind": "agent_prompt", "text": wire, "bytes": wire.len(),
                  "model": model, "historyTurns": history_turns,
                  "handle": mark.handle, "turn": mark.id, "round": mark.round,
                  "eventId": w.map(|x| x.event_id).unwrap_or_default(),
                  "participantId": mark.participant, "visible": true },
    }));
}

fn flush_approvals(
    store: &ConvStore,
    conv: &str,
    mark: &TurnMark,
    approvals: &Approvals,
    emit: &mut dyn FnMut(&Value) -> bool,
) {
    for row in approvals.take_answered(conv) {
        let w = store.append_event(conv, mark.ev("approval", row.clone()));
        let mut card = row;
        card["eventId"] = json!(w.map(|x| x.event_id).unwrap_or_default());
        card["turn"] = json!(mark.id);
        card["handle"] = json!(mark.handle);
        card["visible"] = json!(true);
        let _ = emit(&json!({ "type": "card", "card": card }));
    }
}

enum QueueOutcome {
    Started(Vec<std::sync::Arc<agl::queue::Permit>>),
    Dequeued,
    Deleted,
    Refused(String),
}

#[allow(clippy::too_many_arguments)]
fn queue_wait(
    queues: &crate::queue::Queues,
    store: &ConvStore,
    session_id: &str,
    item_id: &str,
    is_automation: bool,
    check: &dyn Fn(&Value) -> Result<(), String>,
    bump: &dyn Fn(),
    slots: &[String],
    deps: &[crate::agent_loader::ModelDep],
    gw: Option<&crate::aigw::Aigw>,
    sleep: impl Fn(Duration),
    tick: Duration,
) -> QueueOutcome {
    let bump = bump;
    let mut last_reason: Option<String> = None;
    loop {
        let meta = store.effective_session(session_id).and_then(|v| v.get("effective").cloned()).unwrap_or(Value::Null);
        let gate_ok = match check(&meta) {
            Ok(()) => true,
            Err(reason) => {
                if is_automation {
                    store.queue_remove(session_id, item_id);
                    bump();
                    return QueueOutcome::Refused(reason);
                }
                false
            }
        };
        // Drain-then-swap (gateway mode only): hold while this item needs a
        // displacement start and another session's head is servable.
        let held = gate_ok
            && gw.is_some()
            && deps.iter().any(|d| d.is_local())
            && swap_hold(store, gw.unwrap(), session_id, deps);
        let reason = if held {
            crate::queue::REASON_SWAP.to_string()
        } else {
            crate::queue::reason(store, queues, session_id, item_id, gate_ok, slots)
        };
        if last_reason.as_deref() != Some(reason.as_str()) {
            store.queue_set_reason(session_id, item_id, &reason);
            bump();
            last_reason = Some(reason);
        }
        if gate_ok && !held {
            match queues.try_start(store, session_id, item_id, slots) {
                crate::queue::Start::Won(permits) => {
                    bump();
                    return QueueOutcome::Started(permits);
                }
                crate::queue::Start::Gone => {
                    return if store.load(session_id).is_none() {
                        QueueOutcome::Deleted
                    } else {
                        QueueOutcome::Dequeued
                    };
                }
                crate::queue::Start::Later => {}
            }
        } else if store.queue_row(session_id, item_id).is_none() {
            return if store.load(session_id).is_none() {
                QueueOutcome::Deleted
            } else {
                QueueOutcome::Dequeued
            };
        }
        sleep(tick);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_turn(
    app: &Arc<crate::serve::AppState>,
    store: &ConvStore,
    tabs: &LiveTabs,
    rt: &tokio::runtime::Runtime,
    project_root: &str,
    pool: &McpPool,
    cancels: &Cancels,
    approvals: &Arc<Approvals>,
    def: &AgentDef,
    req: TurnRequest,
    emit: &mut dyn FnMut(&Value) -> bool,
) -> Result<(), TurnError> {
    let content = req.content.trim().to_string();
    if content.is_empty() {
        return Err(TurnError::EmptyContent);
    }
    let direct = direct_reply(store, &req);
    // An explicit model on the turn (e.g. a benchmark trial's model overlay)
    // wins over the agent definition's default; the agent's model is the
    // fallback when the request names none.
    let model = normalize_ref(
        app,
        direct
            .as_ref()
            .and_then(|d| d.model.clone())
            .or_else(|| req.model.clone().filter(|m| !m.trim().is_empty()))
            .or_else(|| first_llm_model(app, def))
            .or_else(|| Some(def.model.clone()).filter(|m| !m.trim().is_empty()))
            .or_else(|| req.session_id.as_deref().and_then(|id| store.effective_session(id).and_then(|v| v.get("effective").cloned()))
                .and_then(|v| v.get("model").and_then(Value::as_str).map(String::from))
                .filter(|m| !m.trim().is_empty()))
            .unwrap_or_else(|| default_turn_model(app)),
    );
    let goto_agent = def.name.clone();
    let goto_model = model.clone();
    let session_id = resolve_session(store, tabs, &req)?;
    emit(&json!({ "type": "session", "tabId": req.tab_id, "sessionId": session_id }));

    tabs.set(
        &req.tab_id,
        TabEntry {
            session_id: session_id.clone(),
            agent: req.agent.clone(),
            model: model.clone(),
            ..Default::default()
        },
    );

    let direct_reply_to = if req.direct_reply {
        req.direct_reply_to.as_deref().map(str::trim).filter(|t| !t.is_empty()).unwrap_or("")
    } else { "" };
    let item_id = store.queue_push(
        &session_id,
        &content,
        req.from.as_deref().unwrap_or_default(),
        &def.name,
        &model,
        &req.tab_id,
        direct_reply_to,
    );
    // Gateway mode: pin this turn's local deps against the queue (refcount
    // across queued+active turns, PLAN Q8). The scope ends announced turns
    // and releases the pins on every exit path.
    let turn_deps = crate::agent_loader::with_model_dep(&model, &def.models);
    let mut scope = app.aigw.as_ref().map(|a| {
        crate::aigw::TurnScope::new(a.clone())
    });
    let slot_specs = if app.aigw.is_some() {
        // aigw enforces concurrency authoritatively (PLAN Phase 3.13); the
        // chat-side agl::queue permits are redundant in gateway mode.
        Vec::new()
    } else {
        vec![agl::agent::queue_spec(&model)]
    };
    let mut held_slots: std::collections::HashMap<String, std::sync::Arc<agl::queue::Permit>> =
        std::collections::HashMap::new();
    match queue_wait(
        &app.queues,
        store,
        &session_id,
        &item_id,
        req.tab_id == "automation",
        &|m: &Value| crate::session_props::check(m, def),
        &|| {
            if let Some(send) = &app.queue_sender {
                send();
            }
        },
        &slot_specs,
        &turn_deps,
        app.aigw.as_deref(),
        |_| std::thread::sleep(Duration::from_millis(250)),
        Duration::from_millis(250),
    ) {
        QueueOutcome::Started(permits) => {
            for (spec, p) in slot_specs.iter().cloned().zip(permits) {
                held_slots.insert(spec, p);
            }
        }
        QueueOutcome::Dequeued => {
            emit(&json!({ "type": "done", "ok": true, "dequeued": true, "sessionId": session_id }));
            return Ok(());
        }
        QueueOutcome::Deleted => {
            let text = "session was deleted while waiting";
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": text } }));
            emit(&json!({ "type": "done", "ok": false, "error": text, "sessionId": session_id }));
            return Ok(());
        }
        QueueOutcome::Refused(reason) => {
            let text = format!("cannot run: the session is not configured — {reason}");
            store.set_status(&session_id, "error");
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": text } }));
            emit(&json!({ "type": "done", "ok": false, "error": text, "sessionId": session_id }));
            return Ok(());
        }
    }
    let _running = crate::queue::Running::new(&app.queues, &session_id, &item_id);
    let stop = Armed::new(cancels, &session_id);

    title_from_first_message(store, &session_id, &content);
    store.set_status(&session_id, "running");
    let mut user_payload = serde_json::json!({ "role": "user", "content": content });
    if let Some(from) = req.from.as_ref().filter(|f| !f.trim().is_empty()) {
        user_payload["from"] = json!(from.trim());
    }
    let direct_target: Option<String> = if req.direct_reply {
        req.direct_reply_to.as_deref().map(str::trim).filter(|t| !t.is_empty()).map(String::from)
    } else {
        None
    };
    if let Some(target) = &direct_target {
        user_payload["directReply"] = json!(true);
        user_payload["directReplyTo"] = json!(target);
    }
    let (event_id, ts) = match store.append_event(&session_id, NewEvent::new("context_window", user_payload)) {
        Ok(w) => (w.event_id, w.ts),
        Err(_) => (String::new(), String::new()),
    };
    emit(&json!({
        "type": "card",
        "card": {
            "kind": "user",
            "text": content,
            "from": req.from.as_deref().unwrap_or_default(),
            "eventId": event_id,
            "ts": ts,
            "visible": true,
            "directReply": direct_target.is_some(),
            "directReplyTo": direct_target.as_deref().unwrap_or_default(),
        },
    }));

    let me = store.agent_participants(&session_id).into_iter().next();
    let mark = TurnMark::new(
        me.as_ref().map(|p| p.handle.as_str()).unwrap_or(&def.name),
        me.as_ref().map(|p| p.id),
        0,
    );

    // Gateway mode: announce the turn (aigw's retention gate protects the
    // models an active turn lists), then bring up local deps. Q9: a required
    // dep that fails to start fails the turn; `optional: true` deps are
    // surfaced and skipped.
    if let (Some(aigw), Some(scope)) = (app.aigw.as_ref(), scope.as_mut()) {
        scope.announce(&session_id, &mark.id, &turn_models(&model, &turn_deps));
        let (_ok, errs) = aigw.ensure_all(&turn_deps);
        let mut failed: Vec<String> = Vec::new();
        for (alias, msg) in &errs {
            let required = turn_deps.iter().any(
                |d| d.local_alias().as_deref() == Some(alias.as_str()) && !d.optional,
            );
            if required {
                failed.push(format!("{alias}: {msg}"));
            } else {
                let text = format!("optional model dep {alias} failed to start — {msg}");
                let _ = store.append_event(
                    &session_id,
                    NewEvent::new("error", json!({ "message": text })),
                );
                emit(&json!({ "type": "card", "card": { "kind": "error", "text": text, "visible": true } }));
            }
        }
        if !failed.is_empty() {
            let msg = format!("required model deps failed to start — {}", failed.join("; "));
            store.set_status(&session_id, "error");
            let _ = store.append_event(
                &session_id,
                NewEvent::new("error", json!({ "message": msg })),
            );
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg, "visible": true } }));
            emit(&json!({ "type": "done", "ok": false, "error": msg, "sessionId": session_id }));
            return Err(TurnError::Agent(msg));
        }
    }

    if let Some(p) = me.clone().filter(|_| direct.is_none()) {
        let roster = vec![p];
        let quiet = |store: &ConvStore, emit: &mut dyn FnMut(&Value) -> bool| {
            store.set_status(&session_id, "ready");
            emit(&json!({
                "type": "done", "ok": true, "sessionId": session_id,
                "roundStatus": "settled", "reason": "not_engaged",
            }));
        };
        match classify(store, &roster, &content, emit).first().map(|(_, i)| i.clone()) {
            None => {
                quiet(store, emit);
                return Ok(());
            }
            Some(crate::group::Invite::Ask) => {
                if !decide_now(
                    store, rt, &stop.switch, &session_id, &roster, &roster[0], &content,
                    &mark, emit,
                ) {
                    quiet(store, emit);
                    return Ok(());
                }
            }
            _ => {}
        }
    }

    let context_window = store
        .load(&session_id)
        .and_then(|s| s.get("contextWindow").and_then(|v| v.as_u64()));

    let root = std::path::Path::new(project_root);
    let file_root = file_root_for(store, &session_id, root);
    let sandbox = match crate::sandbox::ensure(store, &session_id, def, &stop.switch) {
        Ok(id) => id.unwrap_or_default(),
        Err(msg) => {
            store.set_status(&session_id, "error");
            let _ = store.append_event(
                &session_id,
                NewEvent::new("error", json!({ "message": msg })),
            );
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg } }));
            emit(&json!({ "type": "done", "ok": false, "error": msg, "sessionId": session_id }));
            return Err(TurnError::Agent(msg));
        }
    };
    let (servers, mcp_errors) = pool.ensure_in_sandbox_cancellable(&def.mcp, &file_root, &sandbox, &stop.switch);
    for e in &mcp_errors {
        if stop.stopped() { break; }
        let _ = store.append_event(&session_id, NewEvent::new("error", json!({ "message": e })));
        emit(&json!({ "type": "card", "card": { "kind": "error", "text": e } }));
    }
    if def.mcp.iter().any(|n| n == SANDBOX_SERVER)
        && !sandbox.is_empty()
        && !stop.stopped()
        && !servers.iter().any(|s| s.name == SANDBOX_SERVER)
    {
        let msg = format!(
            "the sandbox for @{} did not come up — refusing to run outside it",
            def.name
        );
        store.set_status(&session_id, "error");
        let _ = store.append_event(&session_id, NewEvent::new("error", json!({ "message": msg })));
        emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg } }));
        emit(&json!({ "type": "done", "ok": false, "error": msg, "sessionId": session_id }));
        return Err(TurnError::Agent(msg));
    }

    let started = std::time::Instant::now();
    let how = if direct.is_some() {
        "The user sent you a direct reply; you are the only participant answering this turn."
    } else {
        "The user addressed you."
    };
    let mut task = me
        .as_ref()
        .and_then(|p| crate::group::plan(store, &session_id, p, 0, true, how));
    if let (Some(t), Some(d)) = (task.as_mut(), direct.as_ref()) {
        t.context = d.context.clone();
        // Thread-direct event: append the new prompt verbatim to the snapshot.
        t.prompt = content.clone();
    }
    let system = task
        .as_ref()
        .map(|t| t.system_prompt.clone())
        .unwrap_or_else(|| {
            let view = store.effective_session(&session_id).unwrap_or(Value::Null);
            def.system_prompt_with_appendage(view["effective"].get("soul").or_else(|| view["effective"].get("soulAppendage")).and_then(Value::as_str).unwrap_or(""))
        });
    // Direct turns reuse the snapshot's system prompt as-is.
    let system = direct
        .as_ref()
        .and_then(|d| d.system.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(system);
    let prompt = task
        .as_ref()
        .map(|t| t.prompt.clone())
        .unwrap_or_else(|| content.clone());
    let mut factory = Factory {
        model: Some(model.clone()),
        slot: held_slots.get(&agl::agent::queue_spec(&model)).cloned(),
        reasoning_effort: turn_reasoning(def),
        system_prompt: Some(system.clone()).filter(|p| !p.trim().is_empty()),
        retain_history: Some(true),
        parallel_tools: Some(true),
        max_turns: def.max_turns.map(|v| v as usize),
        message_filter: Some(std::sync::Arc::new({
            let root = store.project_root.clone();
            move |msg| crate::media::with_images(&root, msg)
        })),
        ..Default::default()
    };
    if let Some((proxy, ca, key, headers)) =
        gateway_factory(app, &session_id, &mark.id, &def.name, &completion_prefs(def, &model))
    {
        factory.proxy = Some(proxy);
        factory.ca_file = ca;
        factory.api_key = key;
        factory.headers = Some(headers);
    }
    let mut agent = Agent::factory(factory)
        .map_err(|e| TurnError::Agent(e.to_string()))?;
    match &task {
        Some(t) => {
            for msg in &t.context {
                agent.push_context(crate::media::with_images(&store.project_root, msg.clone()));
            }
        }
        None => match direct.as_ref() {
            Some(d) => {
                for msg in &d.context {
                    agent.push_context(crate::media::with_images(&store.project_root, msg.clone()));
                }
            }
            None => {
                for item in store.build_context_window_items(&session_id) {
                    if !item.visible {
                        continue;
                    }
                    if let Some(msg) = item_to_message(&item) {
                        agent.push_context(crate::media::with_images(&store.project_root, msg));
                    }
                }
            }
        },
    }
    let snapshot_acl = direct.as_ref().and_then(|d| d.tool_acl.as_deref());
    let access = tool_access_for(def, snapshot_acl);
    let enabled = access
        .as_ref()
        .map(|(enabled, _)| enabled.clone())
        .or_else(|| def.tools_enabled.clone());
    let allow_text = access
        .as_ref()
        .map(|(_, allow)| allow.clone())
        .unwrap_or_else(|| def.allowlist.clone());
    let rules = allow_text.clone();
    let tool_aliases = tool_aliases_for(def, &servers);
    let tool_count = register_tools(
        &mut agent,
        &servers,
        enabled.as_ref(),
        &allow_text,
        &session_id,
        Arc::clone(approvals),
        Arc::clone(&stop.switch),
        Some(&tool_aliases),
    );
    crate::chat_tools::register(
        &mut agent,
        app,
        enabled.as_ref(),
        &allow_text,
        &session_id,
        Arc::clone(approvals),
        Arc::clone(&stop.switch),
        Some(&tool_aliases),
    );
    crate::codemode::register(
        &mut agent,
        enabled.as_ref(),
        &allow_text,
        &session_id,
        Arc::clone(approvals),
        Arc::clone(&stop.switch),
        Some(&tool_aliases),
    );
    install_tool_list_filter(
        &mut agent,
        &allow_text,
        enabled.as_ref(),
        Some(&tool_aliases),
    );
    let tool_names: Vec<String> = agent.tools.keys().cloned().collect();

    emit(&json!({
        "type": "session",
        "tabId": req.tab_id,
        "sessionId": session_id,
        "agent": def.name,
        "model": model,
        "contextWindow": context_window,
        "tokensUsed": 0,
        "tools": tool_names,
        "mcp": def.mcp,
        "allowlist": rules,
        "effectiveAllowlist": allow_text,
        "allowlistMode": "allowlist",
        "allowlistSource": "agent",
        "projectRoot": project_root,
    }));
    let _ = tool_count;

    let history_turns = task
        .as_ref()
        .map(|t| t.context.len())
        .or_else(|| direct.as_ref().map(|d| d.context.len()))
        .unwrap_or_else(|| store.build_context_window_items(&session_id).len());
    let wire = match &task {
        Some(t) => crate::group::render_wire(&t.messages(), &mark.handle),
        None => format!("{prompt}\n"),
    };
    record_prompt(
        store,
        &session_id,
        &mark,
        &system,
        &wire,
        &model,
        snapshot_acl.unwrap_or(&def.aliases),
        history_turns,
        direct.is_some(),
        emit,
    );

    let mut said = Said::new(mark.participant);
    let mut call_started: std::collections::HashMap<String, std::time::Instant> = std::collections::HashMap::new();
    let mut first_token_at: Option<std::time::Duration> = None;
    let answer = {
        let sid = session_id.clone();
        let who = mark.handle.clone();
        let mut on_event = |e: TurnEvent<'_>| match e {
            TurnEvent::Queued { .. } => {}
            TurnEvent::Delta { text, channel } => {
                if first_token_at.is_none() {
                    first_token_at = Some(started.elapsed());
                }
                match channel {
                Channel::Reasoning => {
                    said.note_reasoning(text);
                    emit(&json!({ "type": "reasoning_delta", "text": text,
                                  "sessionId": sid, "handle": who }));
                }
                Channel::Content => {
                    said.content.push_str(text);
                    emit(&json!({ "type": "assistant_delta", "text": text,
                                  "sessionId": sid, "handle": who }));
                }
                }
            }
            TurnEvent::ToolCall { id, name, args } => {
                said.flush(store, &sid, &mark, emit);
                let w = store.append_event(
                    &sid,
                    mark.ev("tool_call", json!({ "id": id, "name": name, "args": args })),
                );
                call_started.insert(id.to_string(), std::time::Instant::now());
                let (event_id, ts) = w.map(|x| (x.event_id, x.ts)).unwrap_or_default();
                emit(&json!({
                    "type": "card",
                    "card": { "kind": "tool_call", "name": name, "args": args, "callId": id,
                              "eventId": event_id, "ts": ts, "turn": mark.id, "handle": mark.handle,
                              "visible": true },
                }));
            }
            TurnEvent::ToolResult { id, name, text } => {
                flush_approvals(store, &sid, &mark, approvals, emit);
                let ok = !text.starts_with("error:") && !text.starts_with("denied:");
                let ms = call_started.remove(id).map(|t| t.elapsed().as_secs_f64() * 1000.0);
                let mut ev = mark.ev(
                    "tool_result",
                    json!({ "tool_call_id": id, "name": name, "text": text, "ok": ok,
                            "denied": text.starts_with("denied:") }),
                );
                ev.duration_ms = ms;
                let w = store.append_event(&sid, ev);
                let (event_id, ts) = w.map(|x| (x.event_id, x.ts)).unwrap_or_default();
                emit(&json!({
                    "type": "card",
                    "card": { "kind": "tool_result", "name": name, "text": text,
                              "ok": ok, "denied": text.starts_with("denied:"),
                              "callId": id, "ms": ms,
                              "eventId": event_id, "ts": ts, "turn": mark.id, "handle": mark.handle,
                              "visible": true },
                }));
            }
        };
        cancel::block_on(
            rt,
            &stop.switch,
            agent.run_message(
                crate::media::with_images(&store.project_root, Message::user(prompt.clone())),
                true,
                &mut on_event,
            ),
        )
    };

    let answer = match answer {
        Ran::Stopped => {
            said.flush(store, &session_id, &mark, emit);
            let _ = store.append_event(
                &session_id,
                mark.ev("stopped", json!({ "reason": "user" })),
            );
            store.record_turn_complete(&session_id, None);
            emit(&json!({
                "type": "card",
                "card": { "kind": "system", "text": STOPPED_NOTICE, "visible": true },
            }));
            emit(&json!({
                "type": "done", "ok": true, "stopped": true, "sessionId": session_id,
            }));
            return Ok(());
        }
        Ran::Done(Ok(a)) => a,
        Ran::Done(Err(e)) => {
            // Keep whatever streamed before the failure visible as the
            // assistant's partial answer, then surface the error below it.
            said.flush(store, &session_id, &mark, emit);
            store.set_status(&session_id, "error");
            let msg = e.to_string();
            let _ = store.append_event(
                &session_id,
                NewEvent::new("error", json!({ "message": msg })),
            );
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg } }));
            emit(&json!({ "type": "done", "ok": false, "error": msg, "sessionId": session_id }));
            return Err(TurnError::Agent(msg));
        }
    };

    said.finish(store, &session_id, &mark, emit);

    let usage = agent.last_usage.lock().unwrap().clone();
    let finish_reason = agent.last_finish_reason.lock().unwrap().clone();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let tok_per_sec = usage
        .as_ref()
        .and_then(|u| u.completion_tokens)
        .filter(|_| elapsed_ms > 0.0)
        .map(|ct| ct as f64 / (elapsed_ms / 1000.0));
    let telemetry = match &usage {
        Some(u) => json!({
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "cached_tokens": u.cached_tokens(),
            "total_tokens": u.total_tokens,
            "tok_per_sec": tok_per_sec,
            "duration_ms": elapsed_ms,
            "ttft_ms": first_token_at.map(|d| d.as_secs_f64() * 1000.0),
            "model": model,
            "finish_reason": finish_reason,
        }),
        None => Value::Null,
    };
    if let Some(u) = &usage {
        if let Some(p) = u.prompt_tokens {
            emit(&json!({
                "type": "usage",
                "prompt_tokens": p,
                "total_tokens": u.total_tokens,
                "sessionId": session_id,
            }));
            let mut patch = serde_json::Map::new();
            patch.insert("lastPromptTokens".into(), json!(p));
            patch.insert("lastTotalTokens".into(), json!(u.total_tokens));
            patch.insert("lastCompletionTokens".into(), json!(u.completion_tokens));
            store.update_meta(&session_id, patch);
        }
    }

    let _ = store.append_event(&session_id, {
        let mut ev = mark.ev_with(
            "gen_info",
            telemetry.clone(),
            &[("telemetry", telemetry.clone())],
        );
        ev.duration_ms = Some(elapsed_ms);
        ev
    });

    let text = answer.trim().to_string();
    let mut sealed_at = String::new();
    let mut sealed_id = String::new();
    if !text.is_empty() {
        if let Ok(w) = store.append_event(
            &session_id,
            mark.ev_with(
                "context_window",
                json!({ "role": "assistant", "content": text }),
                &[("finish_reason", json!(finish_reason))],
            ),
        ) {
            sealed_at = w.ts;
            sealed_id = w.event_id;
        }
    }
    let label_node = if sealed_id.is_empty() {
        store.cursor(&session_id).unwrap_or_default()
    } else {
        sealed_id.clone()
    };
    apply_pending_labels(store, &session_id, &label_node);
    let handle = store
        .agent_participants(&session_id)
        .first()
        .map(|p| p.handle.clone());
    emit(&json!({
        "type": "card",
        "card": { "kind": "assistant", "text": text, "telemetry": telemetry,
                  "finishReason": finish_reason, "handle": handle, "turn": mark.id, "ts": sealed_at,
                  "eventId": sealed_id, "streaming": false },
    }));

    store.record_turn_complete(&session_id, Some(elapsed_ms));
    if crate::chat_tools::has_pending_goto(&session_id) {
        process_pending_goto(app, store, &session_id, &goto_agent, &goto_model);
    }
    emit(&json!({ "type": "done", "ok": true, "sessionId": session_id }));
    Ok(())
}




#[allow(clippy::too_many_arguments)]
pub fn run_round(
    app: &Arc<crate::serve::AppState>,
    store: &ConvStore,
    tabs: &LiveTabs,
    rt: &tokio::runtime::Runtime,
    project_root: &str,
    pool: &McpPool,
    cancels: &Cancels,
    approvals: &Arc<Approvals>,
    def: &AgentDef,
    req: TurnRequest,
    emit: &mut dyn FnMut(&Value) -> bool,
) -> Result<(), TurnError> {
    let content = req.content.trim().to_string();
    if content.is_empty() {
        return Err(TurnError::EmptyContent);
    }
    let conv = resolve_session(store, tabs, &req)?;
    emit(&json!({ "type": "session", "tabId": req.tab_id, "sessionId": conv }));
    tabs.set(
        &req.tab_id,
        TabEntry {
            session_id: conv.clone(),
            agent: req.agent.clone(),
            model: req.model.clone().unwrap_or_default(),
            ..Default::default()
        },
    );

    let roster = store.participants(&conv);
    let direct = direct_reply(store, &req);
    let direct_pid = direct
        .as_ref()
        .and_then(|d| d.participant)
        .filter(|pid| roster.iter().any(|p| p.is_agent() && p.active && p.id == *pid))
        .or_else(|| {
            req.reply_to
                .as_deref()
                .map(str::trim)
                .filter(|h| !h.is_empty())
                .and_then(|h| {
                    roster
                        .iter()
                        .find(|p| p.is_agent() && p.active && p.handle.eq_ignore_ascii_case(h))
                        .map(|p| p.id)
                })
        });
    let direct_reply_to = if req.direct_reply {
        req.direct_reply_to.as_deref().map(str::trim).filter(|t| !t.is_empty()).unwrap_or("")
    } else { "" };
    let item_id = store.queue_push(
        &conv,
        &content,
        req.from.as_deref().unwrap_or_default(),
        &def.name,
        req.model.as_deref().unwrap_or_default(),
        &req.tab_id,
        direct_reply_to,
    );
    // Gateway mode: pin the round's union of local deps against the queue
    // (PLAN Q8); each participant announces its own turn into the scope.
    let round_dep_list = round_deps(store, &conv, def, direct_pid);
    let mut scope = app.aigw.as_ref().map(|a| {
        crate::aigw::TurnScope::new(a.clone())
    });
    let slot_specs = if app.aigw.is_some() {
        // aigw enforces concurrency authoritatively (PLAN Phase 3.13).
        Vec::new()
    } else {
        round_slot_specs(app, store, &conv, def, direct_pid)
    };
    let mut held_slots: std::collections::HashMap<String, std::sync::Arc<agl::queue::Permit>> =
        std::collections::HashMap::new();
    match queue_wait(
        &app.queues,
        store,
        &conv,
        &item_id,
        req.tab_id == "automation",
        &|m: &Value| crate::session_props::check(m, def),
        &|| {
            if let Some(send) = &app.queue_sender {
                send();
            }
        },
        &slot_specs,
        &round_dep_list,
        app.aigw.as_deref(),
        |_| std::thread::sleep(Duration::from_millis(250)),
        Duration::from_millis(250),
    ) {
        QueueOutcome::Started(permits) => {
            for (spec, p) in slot_specs.iter().cloned().zip(permits) {
                held_slots.insert(spec, p);
            }
        }
        QueueOutcome::Dequeued => {
            emit(&json!({ "type": "done", "ok": true, "dequeued": true, "sessionId": conv }));
            return Ok(());
        }
        QueueOutcome::Deleted => {
            let text = "session was deleted while waiting";
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": text } }));
            emit(&json!({ "type": "done", "ok": false, "error": text, "sessionId": conv }));
            return Ok(());
        }
        QueueOutcome::Refused(reason) => {
            let text = format!("cannot run: the session is not configured — {reason}");
            store.set_status(&conv, "error");
            emit(&json!({ "type": "card", "card": { "kind": "error", "text": text } }));
            emit(&json!({ "type": "done", "ok": false, "error": text, "sessionId": conv }));
            return Ok(());
        }
    }
    let _running = crate::queue::Running::new(&app.queues, &conv, &item_id);
    let stop = Armed::new(cancels, &conv);

    title_from_first_message(store, &conv, &content);
    store.set_status(&conv, "running");
    let mut user_payload = serde_json::json!({ "role": "user", "content": content });
    if let Some(from) = req.from.as_ref().filter(|f| !f.trim().is_empty()) {
        user_payload["from"] = json!(from.trim());
    }
    let direct_target: Option<String> = if req.direct_reply {
        req.direct_reply_to.as_deref().map(str::trim).filter(|t| !t.is_empty()).map(String::from)
    } else {
        None
    };
    if let Some(target) = &direct_target {
        user_payload["directReply"] = json!(true);
        user_payload["directReplyTo"] = json!(target);
    }
    let user_node = store
        .append_event(&conv, NewEvent::new("context_window", user_payload))
        .map_err(|e| TurnError::Store(e.to_string()))?;
    emit(&json!({
        "type": "card",
        "card": {
            "kind": "user",
            "text": content,
            "from": req.from.as_deref().unwrap_or_default(),
            "eventId": user_node.event_id,
            "ts": user_node.ts,
            "visible": true,
            "directReply": direct_target.is_some(),
            "directReplyTo": direct_target.as_deref().unwrap_or_default(),
        },
    }));

    let header = store.effective_session(&conv).and_then(|v| v.get("effective").cloned()).unwrap_or(Value::Null);

    if !roster.iter().any(|p| p.is_agent() && p.active) {
        let humans = roster.iter().filter(|p| !p.is_agent() && p.active).count();
        if humans < 2 {
            let notice = "No agents in this conversation yet. \
                          Invite one with /invite @name — see the Agents rail.";
            emit(&json!({
                "type": "card",
                "card": { "kind": "system", "text": notice, "visible": true },
            }));
        }
        store.set_status(&conv, "ready");
        emit(&json!({
            "type": "done", "ok": true, "sessionId": conv,
            "rounds": 0, "messages": 0,
            "roundStatus": "settled", "reason": "no_agents",
            "userEventId": user_node.event_id,
        }));
        return Ok(());
    }
    let routing = header
        .get("routing")
        .and_then(|v| v.as_str())
        .filter(|v| !v.is_empty())
        .unwrap_or("everyone")
        .to_string();

    emit(&json!({
        "type": "session",
        "tabId": req.tab_id,
        "sessionId": conv,
        "participants": roster.iter().map(|p| p.to_json()).collect::<Vec<_>>(),
        "routing": routing,
        "projectRoot": project_root,
    }));

    let invites: Vec<(i64, crate::group::Invite)> = match direct_pid {
        Some(pid) => vec![(pid, crate::group::Invite::Mentioned)],
        None => {
            if routing == "lead" {
                lead_assignment(app, store, rt, &stop.switch, &conv, &roster, &content, emit)
                    .into_iter()
                    .map(|pid| (pid, crate::group::Invite::Mentioned))
                    .collect()
            } else if routing == "everyone" {
                roster
                    .iter()
                    .filter(|p| p.is_agent() && p.active)
                    .map(|p| (p.id, crate::group::Invite::Always))
                    .collect()
            } else {
                classify(store, &roster, &content, emit)
            }
        }
    };
    let mut responders: Vec<i64> = if crate::group::mentions(&content).is_empty() {
        invites.iter().map(|(pid, _)| *pid).collect()
    } else {
        crate::group::responders(&roster, &content, 0, &[], &[])
    };
    let mut round_index: i64 = 0;
    let mut published: usize = 0;

    let settled = 'rounds: loop {
        if stop.stopped() {
            break crate::group::Settled::Stopped;
        }
        if let Some(s) = crate::group::check_bounds(round_index, published, responders.len()) {
            break s;
        }
        let mut round_texts: Vec<(i64, String)> = Vec::new();
        let mut replied: Vec<i64> = Vec::new();

        for pid in responders.clone() {
            if stop.stopped() {
                break 'rounds crate::group::Settled::Stopped;
            }
            let Some(me) = roster.iter().find(|p| p.id == pid).cloned() else { continue };
            let reply_required = round_index == 0;
            let how = if round_index == 0 {
                if direct_pid == Some(me.id) {
                    "The user sent you a direct reply; you are the only participant answering this turn."
                } else if crate::group::mentions(&content).contains(&me.handle) {
                    "The user directly addressed you."
                } else {
                    "The conversation picked you to answer the user's message."
                }
            } else {
                ""
            };
            let Some(mut task) = crate::group::plan(store, &conv, &me, round_index, reply_required, how)
            else {
                continue;
            };
            if round_index == 0 {
                if let Some(d) = direct
                    .as_ref()
                    .filter(|d| d.participant.map_or(true, |pid| pid == me.id))
                {
                    task.context = d.context.clone();
                    // Thread-direct event: append the new prompt verbatim.
                    task.prompt = content.clone();
                }
            }

            emit(&json!({
                "type": "speaking",
                "sessionId": conv,
                "participantId": me.id,
                "handle": me.handle,
                "round": round_index,
                "taskId": task.task_id,
            }));

            let mut participant_def = me.agent_name.as_deref()
                .and_then(|name| store.agents().get(name))
                .unwrap_or_else(|| def.clone());
            let snapshot_acl = direct
                .as_ref()
                .filter(|d| round_index == 0 && d.participant.map_or(true, |pid| pid == me.id))
                .and_then(|d| d.tool_acl.clone());
            let is_direct = round_index == 0
                && direct
                    .as_ref()
                    .filter(|d| d.participant.map_or(true, |pid| pid == me.id))
                    .is_some();
            let snapshot_system = direct
                .as_ref()
                .filter(|d| round_index == 0 && d.participant.map_or(true, |pid| pid == me.id))
                .and_then(|d| d.system.clone())
                .filter(|s| !s.trim().is_empty());
            let model = normalize_ref(
                app,
                direct
                    .as_ref()
                    .filter(|d| round_index == 0 && d.participant.map_or(true, |pid| pid == me.id))
                    .and_then(|d| d.model.clone())
                    .or_else(|| first_llm_model(app, &participant_def))
                    .or_else(|| Some(participant_def.model.clone()).filter(|m| !m.trim().is_empty()))
                    .or_else(|| header.get("model").and_then(|v| v.as_str()).map(String::from).filter(|m| !m.trim().is_empty()))
                    .unwrap_or_else(|| default_turn_model(app)),
            );
            let mark = TurnMark::new(&me.handle, Some(me.id), round_index);

            if round_index == 0
                && invites
                    .iter()
                    .any(|(id, inv)| *id == pid && *inv == crate::group::Invite::Ask)
                && !decide_now(
                    store, rt, &stop.switch, &conv, &roster, &me, &content, &mark, emit,
                )
            {
                continue;
            }
            crate::serve::gate_mcp(&conv, &mut participant_def.mcp);
            let root = std::path::Path::new(project_root);
            let file_root = file_root_for(store, &conv, root);
            let sandbox = match crate::sandbox::ensure(store, &conv, &participant_def, &stop.switch) {
                Ok(id) => id.unwrap_or_default(),
                Err(msg) => {
                    let _ = store.append_event(
                        &conv,
                        mark.ev("error", json!({ "message": msg, "handle": me.handle })),
                    );
                    emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg } }));
                    continue;
                }
            };
            let (servers, mcp_errors) =
                pool.ensure_in_sandbox_cancellable(&participant_def.mcp, &file_root, &sandbox, &stop.switch);
            for e in &mcp_errors {
                if stop.stopped() { break; }
                let _ = store.append_event(&conv, mark.ev("error", json!({ "message": e })));
                emit(&json!({ "type": "card", "card": { "kind": "error", "text": e } }));
            }
            if participant_def.mcp.iter().any(|n| n == SANDBOX_SERVER)
                && !sandbox.is_empty()
                && !stop.stopped()
                && !servers.iter().any(|s| s.name == SANDBOX_SERVER)
            {
                let msg = format!(
                    "the sandbox for @{} did not come up — refusing to run outside it",
                    participant_def.name
                );
                let _ = store.append_event(
                    &conv,
                    mark.ev("error", json!({ "message": msg, "handle": me.handle })),
                );
                emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg } }));
                continue;
            }
            let (reply, finish_reason) = match run_participant(
                app, store, rt, &stop.switch, approvals, &servers, &participant_def, &conv, &me,
                &task, &model, snapshot_acl.as_deref(), snapshot_system.as_deref(), is_direct,
                &held_slots, scope.as_mut(), &mark, emit,
            ) {
                Ok(r) => r,
                Err(TurnError::Stopped) => break 'rounds crate::group::Settled::Stopped,
                Err(e) => {
                    let msg = e.to_string();
                    let _ = store.append_event(
                        &conv,
                        mark.ev("error", json!({ "message": msg, "handle": me.handle })),
                    );
                    emit(&json!({ "type": "card", "card": { "kind": "error", "text": msg } }));
                    continue;
                }
            };

            let reply = crate::group::strip_echoed_prefix(&reply, &me.handle);

            if crate::group::is_pass(&reply) {
                store.append_own_turn(&conv, me.id, &task.prompt, &reply, Some(&task.task_id));
                advance(store, &conv, &me.id, task.seen_through_seq, round_index, &task.task_id);
                emit(&json!({
                    "type": "passed",
                    "sessionId": conv,
                    "participantId": me.id,
                    "handle": me.handle,
                    "round": round_index,
                }));
                replied.push(me.id);
                continue;
            }

            let text = crate::group::clamp_message(&reply);
            let node = store
                .append_event(
                    &conv,
                    mark.ev_with(
                        "context_window",
                        json!({ "role": "assistant", "content": text }),
                        &[("finish_reason", json!(finish_reason))],
                    ),
                )
                .map_err(|e| TurnError::Store(e.to_string()))?;
            apply_pending_labels(store, &conv, &node.event_id);
            store.append_own_turn(&conv, me.id, &task.prompt, &text, Some(&task.task_id));
            let seq = store.node(&node.event_id).map(|n| n.seq).unwrap_or(task.seen_through_seq);
            advance(store, &conv, &me.id, seq, round_index, &task.task_id);

            emit(&json!({
                "type": "card",
                "card": {
                    "kind": "assistant", "text": text, "eventId": node.event_id,
                    "finishReason": finish_reason, "participantId": me.id, "handle": me.handle, "turn": mark.id,
                    "ts": node.ts,
                    "round": round_index, "streaming": false, "visible": true,
                },
            }));
            round_texts.push((me.id, text));
            replied.push(me.id);
            published += 1;
            if published >= crate::group::MAX_MESSAGES {
                break;
            }
        }

        if direct.is_some() {
            break crate::group::Settled::SilentRound;
        }
        round_index += 1;
        responders = crate::group::responders(&roster, &content, round_index, &round_texts, &replied);
        if responders.is_empty() {
            break crate::group::Settled::SilentRound;
        }
    };

    let s = settled;
    let mut patch = serde_json::Map::new();
    patch.insert("roundIndex".into(), json!(round_index));
    patch.insert("roundStatus".into(), json!(s.status()));
    store.update_meta(&conv, patch);
    for p in roster.iter().filter(|p| p.is_agent()) {
        let (seq, _, _, _) = store.participant_view(&conv, p.id);
        store.set_participant_view(&conv, p.id, seq, round_index, false, None, Some(s.status()));
    }
    store.record_turn_complete(&conv, None);
    if crate::chat_tools::has_pending_goto(&conv) {
        process_pending_goto(app, store, &conv, "", "");
    }
    let was_stopped = s == crate::group::Settled::Stopped;
    if was_stopped {
        let _ = store.append_event(
            &conv,
            NewEvent::new("stopped", json!({ "reason": "user" })),
        );
        emit(&json!({
            "type": "card",
            "card": { "kind": "system", "text": STOPPED_NOTICE, "visible": true },
        }));
    }
    emit(&json!({
        "type": "done",
        "ok": true,
        "stopped": was_stopped,
        "sessionId": conv,
        "rounds": round_index,
        "messages": published,
        "roundStatus": s.status(),
        "reason": s.reason(),
        "userEventId": user_node.event_id,
    }));
    Ok(())
}

fn round_slot_specs(app: &crate::serve::AppState, store: &ConvStore, conv: &str, def: &AgentDef, only: Option<i64>) -> Vec<String> {
    let header = store.effective_session(conv).and_then(|v| v.get("effective").cloned()).unwrap_or(Value::Null);
    let agents = store.agents();
    let mut out: Vec<String> = Vec::new();
    for me in store.agent_participants(conv) {
        if only.is_some_and(|pid| me.id != pid) {
            continue;
        }
        let pdef = me
            .agent_name
            .as_deref()
            .and_then(|n| agents.get(n))
            .unwrap_or_else(|| def.clone());
        let model = first_llm_model(app, &pdef)
            .or_else(|| Some(pdef.model.clone()).filter(|m| !m.trim().is_empty()))
            .or_else(|| {
                header
                    .get("model")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .filter(|m| !m.trim().is_empty())
            })
            .unwrap_or_else(|| DEFAULT_MODEL.into());
        let spec = agl::agent::queue_spec(&model);
        if !out.contains(&spec) {
            out.push(spec);
        }
    }
    out.sort();
    out
}

fn advance(store: &ConvStore, conv: &str, pid: &i64, seq: i64, round: i64, task_id: &str) {
    store.set_participant_view(conv, *pid, seq, round, false, Some(task_id), Some("running"));
}

#[allow(clippy::too_many_arguments)]
fn run_participant(
    app: &Arc<crate::serve::AppState>,
    store: &ConvStore,
    rt: &tokio::runtime::Runtime,
    stop: &Arc<Cancel>,
    approvals: &Arc<Approvals>,
    servers: &[Arc<McpServer>],
    def: &AgentDef,
    conv: &str,
    me: &crate::conv_store::Participant,
    task: &crate::group::Task,
    model: &str,
    snapshot_acl: Option<&str>,
    snapshot_system: Option<&str>,
    is_direct: bool,
    held_slots: &std::collections::HashMap<String, std::sync::Arc<agl::queue::Permit>>,
    scope: Option<&mut crate::aigw::TurnScope>,
    mark: &TurnMark,
    emit: &mut dyn FnMut(&Value) -> bool,
) -> Result<(String, Option<String>), TurnError> {
    // Direct (thread) events reuse the snapshot's system prompt as-is.
    let system = snapshot_system
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let system = match system {
        Some(s) => s,
        None => if task.system_prompt.trim().is_empty() {
        let view = store.effective_session(conv).unwrap_or(Value::Null);
        let base = def.system_prompt_with_appendage(view["effective"].get("soul").or_else(|| view["effective"].get("soulAppendage")).and_then(Value::as_str).unwrap_or(""));
        format!(
            "{base}\n\nYou are @{} in a conversation with other participants. \
             Reply as yourself only.",
            me.handle
        )
        .trim()
        .to_string()
    } else {
        task.system_prompt.clone()
    }
    };
    // Gateway mode: ensure this participant's local deps, announce the turn,
    // and route the completion through aigw with metadata headers. Q9:
    // a required-dep failure skips this participant with the error surfaced;
    // `optional: true` deps are surfaced and skipped.
    let mut gw_opts = None;
    if let Some(aigw) = app.aigw.as_ref() {
        let part_deps = crate::agent_loader::with_model_dep(model, &def.models);
        let (_ok, errs) = aigw.ensure_all(&part_deps);
        let mut failed: Option<String> = None;
        for (alias, msg) in &errs {
            let required = part_deps
                .iter()
                .any(|d| d.local_alias().as_deref() == Some(alias.as_str()) && !d.optional);
            if required && failed.is_none() {
                failed = Some(format!("required model dep {alias} failed to start — {msg}"));
            } else if !required {
                emit(&json!({ "type": "card", "card": { "kind": "error", "text": format!("optional model dep {alias}: {msg}"), "visible": true } }));
            }
        }
        if let Some(msg) = failed {
            return Err(TurnError::Agent(msg));
        }
        if let Some(scope) = scope {
            scope.announce(conv, &mark.id, &turn_models(model, &part_deps));
        }
        gw_opts = gateway_factory(app, conv, &mark.id, &def.name, &completion_prefs(def, model));
    }
    let mut factory = Factory {
        model: Some(model.to_string()),
        slot: held_slots.get(&agl::agent::queue_spec(model)).cloned(),
        reasoning_effort: Some(me.reasoning_effort.clone()).filter(|s| !s.trim().is_empty()).or_else(|| turn_reasoning(def)),
        system_prompt: Some(system.clone()),
        retain_history: Some(true),
        parallel_tools: Some(true),
        max_turns: def.max_turns.map(|v| v as usize),
        message_filter: Some(std::sync::Arc::new({
            let root = store.project_root.clone();
            move |msg| crate::media::with_images(&root, msg)
        })),
        ..Default::default()
    };
    if let Some((proxy, ca, key, headers)) = gw_opts {
        factory.proxy = Some(proxy);
        factory.ca_file = ca;
        factory.api_key = key;
        factory.headers = Some(headers);
    }
    let mut agent = Agent::factory(factory)
        .map_err(|e| TurnError::Agent(e.to_string()))?;
    for msg in &task.context {
        agent.push_context(crate::media::with_images(&store.project_root, msg.clone()));
    }

    let access = tool_access_for(def, snapshot_acl);
    let enabled = access
        .as_ref()
        .map(|(enabled, _)| enabled.clone())
        .or_else(|| def.tools_enabled.clone());
    let allow_text = access
        .as_ref()
        .map(|(_, allow)| allow.clone())
        .unwrap_or_else(|| def.allowlist.clone());
    let tool_aliases = tool_aliases_for(def, servers);
    register_tools(
        &mut agent,
        servers,
        enabled.as_ref(),
        &allow_text,
        conv,
        Arc::clone(approvals),
        Arc::clone(stop),
        Some(&tool_aliases),
    );
    crate::chat_tools::register(
        &mut agent,
        app,
        enabled.as_ref(),
        &allow_text,
        conv,
        Arc::clone(approvals),
        Arc::clone(stop),
        Some(&tool_aliases),
    );
    crate::codemode::register(
        &mut agent,
        enabled.as_ref(),
        &allow_text,
        conv,
        Arc::clone(approvals),
        Arc::clone(stop),
        Some(&tool_aliases),
    );
    install_tool_list_filter(
        &mut agent,
        &allow_text,
        enabled.as_ref(),
        Some(&tool_aliases),
    );

    record_prompt(
        store,
        conv,
        mark,
        &system,
        &crate::group::render_wire(&task.messages(), &task.handle),
        model,
        snapshot_acl.unwrap_or(&def.aliases),
        task.context.len(),
        is_direct,
        emit,
    );

    let mut said = Said::new(Some(me.id));
    let mut call_started: std::collections::HashMap<String, std::time::Instant> = std::collections::HashMap::new();
    let handle = me.handle.clone();
    let pid = me.id;
    let answer = {
        let mut on_event = |e: TurnEvent<'_>| match e {
            TurnEvent::Queued { .. } => {}
            TurnEvent::Delta { text, channel } => match channel {
                Channel::Reasoning => {
                    said.note_reasoning(text);
                    emit(&json!({ "type": "reasoning_delta", "text": text,
                                  "sessionId": conv, "handle": handle, "participantId": pid }));
                }
                Channel::Content => {
                    said.content.push_str(text);
                    emit(&json!({ "type": "assistant_delta", "text": text,
                                  "sessionId": conv, "handle": handle, "participantId": pid }));
                }
            },
            TurnEvent::ToolCall { id, name, args } => {
                said.flush(store, conv, mark, emit);
                let w = store.append_event(
                    conv,
                    mark.ev("tool_call", json!({ "id": id, "name": name, "args": args })),
                );
                call_started.insert(id.to_string(), std::time::Instant::now());
                let (event_id, ts) = w.map(|x| (x.event_id, x.ts)).unwrap_or_default();
                emit(&json!({
                    "type": "card",
                    "card": { "kind": "tool_call", "name": name, "args": args, "callId": id,
                              "eventId": event_id, "ts": ts, "participantId": pid,
                              "turn": mark.id, "handle": handle, "visible": true },
                }));
            }
            TurnEvent::ToolResult { id, name, text } => {
                flush_approvals(store, conv, mark, approvals, emit);
                let ok = !text.starts_with("error:") && !text.starts_with("denied:");
                let ms = call_started.remove(id).map(|t| t.elapsed().as_secs_f64() * 1000.0);
                let mut ev = mark.ev(
                    "tool_result",
                    json!({ "tool_call_id": id, "name": name, "text": text,
                            "ok": ok, "denied": text.starts_with("denied:") }),
                );
                ev.duration_ms = ms;
                let w = store.append_event(conv, ev);
                let (event_id, ts) = w.map(|x| (x.event_id, x.ts)).unwrap_or_default();
                emit(&json!({
                    "type": "card",
                    "card": { "kind": "tool_result", "name": name, "text": text, "ok": ok,
                              "denied": text.starts_with("denied:"), "callId": id, "ms": ms,
                              "eventId": event_id, "ts": ts,
                              "participantId": pid, "turn": mark.id, "handle": handle,
                              "visible": true },
                }));
            }
        };
        cancel::block_on(
            rt,
            stop,
            agent.run_message(
                crate::media::with_images(&store.project_root, Message::user(task.prompt.clone())),
                true,
                &mut on_event,
            ),
        )
    };

    let answer = match answer {
        Ran::Stopped => {
            said.flush(store, conv, mark, emit);
            return Err(TurnError::Stopped);
        }
        Ran::Done(r) => {
            if let Err(e) = r {
                said.flush(store, conv, mark, emit);
                return Err(TurnError::Agent(e.to_string()));
            }
            r.unwrap()
        }
    };

    said.finish(store, conv, mark, emit);
    let finish_reason = agent.last_finish_reason.lock().unwrap().clone();
    Ok((answer, finish_reason))
}

fn lead_assignment(
    app: &Arc<crate::serve::AppState>,
    store: &ConvStore,
    rt: &tokio::runtime::Runtime,
    stop: &Arc<Cancel>,
    conv: &str,
    roster: &[crate::conv_store::Participant],
    content: &str,
    emit: &mut dyn FnMut(&Value) -> bool,
) -> Vec<i64> {
    let agents: Vec<&crate::conv_store::Participant> =
        roster.iter().filter(|p| p.is_agent() && p.active).collect();
    let header = store
        .effective_session(conv)
        .and_then(|v| v.get("effective").cloned())
        .unwrap_or(Value::Null);
    let configured = header
        .get("lead")
        .and_then(Value::as_str)
        .map(|s| s.trim().trim_start_matches('@').to_lowercase())
        .filter(|s| !s.is_empty());
    let mut lead_part: Option<&crate::conv_store::Participant> = configured
        .as_ref()
        .and_then(|name| {
            agents.iter().copied().find(|p| {
                p.handle.eq_ignore_ascii_case(name)
                    || p.agent_name
                        .as_deref()
                        .is_some_and(|n| n.eq_ignore_ascii_case(name))
            })
        });
    if lead_part.is_none() && configured.is_none() {
        lead_part = agents
            .iter()
            .copied()
            .find(|p| p.role.as_deref() == Some("lead"))
            .or_else(|| agents.first().copied());
    }
    let lead_def = configured
        .as_ref()
        .and_then(|name| store.agents().get(name))
        .or_else(|| {
            lead_part
                .and_then(|p| p.agent_name.as_deref())
                .and_then(|n| store.agents().get(n))
        });
    let lead_handle = lead_part
        .map(|p| p.handle.clone())
        .or_else(|| configured.clone())
        .or_else(|| lead_def.as_ref().map(|d| d.name.to_ascii_lowercase()));
    let Some(lead_handle) = lead_handle else {
        return Vec::new();
    };
    let Some(lead_def) = lead_def else {
        return lead_part.map(|p| vec![p.id]).unwrap_or_default();
    };

    let mut lines = vec![format!(
        "[Conversation: \"{}\"] You are @{}, the lead of this conversation.",
        header.get("title").and_then(Value::as_str).unwrap_or("untitled"),
        lead_handle
    )];
    if let Some(p) = header
        .get("purpose")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        lines.push(String::new());
        lines.push(format!("Conversation purpose (set by the user): {p}"));
    }
    lines.push(String::new());
    lines.push("Participants:".to_string());
    for p in &agents {
        if p.handle.eq_ignore_ascii_case(&lead_handle) {
            lines.push(format!("- @{} (you)", p.handle));
        } else {
            lines.push(format!("- @{}", p.handle));
        }
    }
    lines.push(String::new());
    lines.push("The message (from the user):".to_string());
    lines.push(format!("  {}", content.replace('\n', "\n  ")));
    lines.push(String::new());
    lines.push(
        "Call the `chat__route` tool with {\"agent\": \"@handle\"} to choose which participant should answer."
            .to_string(),
    );
    let prompt = lines.join("\n");

    let model = normalize_ref(
        app,
        first_llm_model(app, &lead_def)
            .or_else(|| lead_part.and_then(|p| p.model.clone()).filter(|m| !m.trim().is_empty()))
            .or_else(|| Some(lead_def.model.clone()).filter(|m| !m.trim().is_empty()))
            .or_else(|| header.get("model").and_then(|v| v.as_str()).map(String::from))
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| default_turn_model(app)),
    );
    let prefs = completion_prefs(&lead_def, &model);
    let mark = TurnMark::new(&lead_handle, lead_part.map(|p| p.id), 0);
    let mut factory = Factory {
        model: Some(model),
        system_prompt: Some(lead_def.system_prompt()),
        reasoning_effort: Some(header.get("leadReasoning").and_then(Value::as_str).unwrap_or("").to_string()).filter(|s| !s.trim().is_empty()).or_else(|| turn_reasoning(&lead_def)),
        retain_history: Some(false),
        ..Default::default()
    };
    if let Some((proxy, ca, key, headers)) =
        gateway_factory(app, conv, &mark.id, &lead_handle, &prefs)
    {
        factory.proxy = Some(proxy);
        factory.ca_file = ca;
        factory.api_key = key;
        factory.headers = Some(headers);
    }
    let result = Agent::factory(factory).ok().and_then(|mut a| {
        let enabled = vec![crate::chat_tools::tool_name_for("route")];
        crate::chat_tools::register(
            &mut a,
            app,
            Some(&enabled),
            "chat__route",
            conv,
            std::sync::Arc::clone(&app.approvals),
            std::sync::Arc::clone(stop),
            None,
        );
        match cancel::block_on(rt, stop, a.run(&prompt)) {
            Ran::Done(r) => r.ok(),
            Ran::Stopped => None,
        }
    });
    if let Some(target) = crate::chat_tools::take_route_target(conv) {
        let ids: Vec<i64> = agents
            .iter()
            .filter(|p| {
                p.handle.eq_ignore_ascii_case(&target)
                    || p.agent_name
                        .as_deref()
                        .is_some_and(|n| n.eq_ignore_ascii_case(&target))
            })
            .map(|p| p.id)
            .collect();
        if !ids.is_empty() {
            emit(&json!({ "type": "routed", "sessionId": conv, "by": lead_handle,
                          "assigned": ids.iter().map(|id| {
                              agents.iter().find(|p| p.id == *id).map(|p| p.handle.clone()).unwrap_or_default()
                          }).collect::<Vec<_>>() }));
            return ids;
        }
    }
    match result.and_then(|r| crate::group::parse_assignment(&r)) {
        Some(handles) if !handles.is_empty() => {
            let ids: Vec<i64> = agents
                .iter()
                .filter(|p| handles.contains(&p.handle))
                .map(|p| p.id)
                .collect();
            emit(&json!({ "type": "routed", "sessionId": conv, "by": lead_handle,
                          "assigned": handles }));
            if ids.is_empty() {
                lead_part.map(|p| vec![p.id]).unwrap_or_default()
            } else {
                ids
            }
        }
        _ => {
            let ids: Vec<i64> = lead_part.map(|p| vec![p.id]).unwrap_or_default();
            emit(&json!({ "type": "routed", "sessionId": conv, "by": lead_handle,
                          "assigned": [lead_handle.clone()], "fallback": true }));
            ids
        }
    }
}

fn classify(
    store: &ConvStore,
    roster: &[crate::conv_store::Participant],
    content: &str,
    emit: &mut dyn FnMut(&Value) -> bool,
) -> Vec<(i64, crate::group::Invite)> {
    let agents = store.agents();
    let engagement_of = |p: &crate::conv_store::Participant| {
        if let Some(over) = p.engagement.as_deref().filter(|s| !s.trim().is_empty()) {
            return crate::agent_loader::Engagement::parse(over);
        }
        p.agent_name
            .as_deref()
            .and_then(|n| agents.get(n))
            .map(|d| d.engagement())
            .unwrap_or(crate::agent_loader::Engagement::Engaged)
    };

    let mut out = Vec::new();
    for (pid, invite) in crate::group::invitations(roster, &engagement_of, content) {
        let Some(me) = roster.iter().find(|p| p.id == pid) else { continue };
        if invite == crate::group::Invite::Skip {
            emit(&json!({
                "type": "not_speaking", "participantId": pid, "handle": me.handle,
                "reason": "invoked", "detail": "waiting to be @mentioned",
            }));
            continue;
        }
        out.push((pid, invite));
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn decide_now(
    store: &ConvStore,
    rt: &tokio::runtime::Runtime,
    stop: &Cancel,
    conv: &str,
    roster: &[crate::conv_store::Participant],
    me: &crate::conv_store::Participant,
    content: &str,
    mark: &TurnMark,
    emit: &mut dyn FnMut(&Value) -> bool,
) -> bool {
    let user_label = store.user_label();
    let mut history: Vec<String> = Vec::new();
    let mut headed: Option<(i32, i32)> = None;
    for (ts, sender, text) in crate::group::history_entries(&store.path(conv), roster, &user_label) {
        if let Some(e) = crate::environment::epoch_from_iso(&ts) {
            let key = crate::environment::day_key(e);
            if headed != Some(key) {
                if let Some(h) = crate::relevance::day_header(&ts) {
                    history.push(h);
                }
                headed = Some(key);
            }
        }
        history.push(crate::relevance::history_line(&ts, &sender, &text));
    }

    let identity = me
        .agent_name
        .as_deref()
        .and_then(|n| store.agents().get(n))
        .map(|d| {
            let view = store.effective_session(conv).unwrap_or(Value::Null);
            d.system_prompt_with_appendage(view["effective"].get("soul").or_else(|| view["effective"].get("soulAppendage")).and_then(Value::as_str).unwrap_or(""))
        })
        .unwrap_or_else(|| me.system_prompt.clone());
    let verdict = crate::relevance::should_speak(rt, stop, me, &identity, &history);

    let payload = verdict.to_json();
    let w = store.append_event(conv, mark.ev("decision", payload.clone()));
    emit(&json!({
        "type": "card",
        "card": { "kind": "decision", "handle": me.handle, "turn": mark.id,
                  "participantId": me.id, "verdict": payload,
                  "speak": verdict.speak, "confidence": verdict.confidence,
                  "reason": verdict.reason, "error": verdict.error,
                  "eventId": w.map(|x| x.event_id).unwrap_or_default(),
                  "visible": true },
    }));
    emit(&json!({
        "type": if verdict.speak { "speaking_because" } else { "not_speaking" },
        "sessionId": conv, "participantId": me.id, "handle": me.handle,
        "reason": "relevant", "verdict": verdict.to_json(),
    }));
    let _ = content;
    verdict.speak
}
