use std::path::{Path, PathBuf};

use crate::mcp::{Framing, ServerSpec};

pub fn config_path() -> PathBuf {
    std::env::var_os("CHAT_MCP_CONFIG").map(PathBuf::from).unwrap_or_else(|| {
        let root = std::env::var_os("ANGELA_ROOT").map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        crate::db::data_dir(&root).join("mcp.json")
    })
}

fn servers() -> serde_json::Map<String, serde_json::Value> {
    let path = config_path();
    match std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok()) {
        Some(v) => v.get("mcpServers").and_then(|v| v.as_object()).cloned().unwrap_or_default(),
        None => { eprintln!("[mcp] could not read MCP configuration: {}", path.display()); Default::default() }
    }
}

pub fn names() -> Vec<String> {
    servers().into_iter().filter(|(_, v)| v.get("disabled").and_then(|v| v.as_bool()) != Some(true))
        .map(|(name, _)| name).collect()
}

/// What the UI needs to know about each configured server.
pub struct PresetInfo {
    pub name: String,
    pub description: String,
    pub disabled: bool,
}

pub fn all() -> Vec<PresetInfo> {
    servers()
        .into_iter()
        .map(|(name, v)| PresetInfo {
            description: v
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            disabled: v.get("disabled").and_then(|v| v.as_bool()).unwrap_or(false),
            name,
        })
        .collect()
}

fn expand(value: &str, root: &Path) -> String {
    let mut s = value.replace("${projectRoot}", &root.to_string_lossy());
    while let Some(start) = s.find("${env:") {
        let Some(end_offset) = s[start..].find('}') else { break };
        let end = start + end_offset;
        let val = std::env::var(&s[start + 6..end]).unwrap_or_default();
        s.replace_range(start..=end, &val);
    }
    s
}

pub fn preset(name: &str, file_root: &Path) -> Option<ServerSpec> {
    spec_of(servers().get(name)?, name, file_root)
}

pub fn preset_sandbox(name: &str, file_root: &Path) -> Option<ServerSpec> {
    let entries = servers();
    let v = entries.get(name)?;
    if v.get("disabled").and_then(|v| v.as_bool()) == Some(true) { return None; }
    spec_of(v.get("sandbox")?, name, file_root)
}

fn spec_of(v: &serde_json::Value, name: &str, file_root: &Path) -> Option<ServerSpec> {
    let url = v.get("url").and_then(|v| v.as_str()).map(str::to_string);
    let command = match v.get("command").and_then(|v| v.as_str()) {
        Some(c) => expand(c, file_root),
        None if url.is_some() => String::new(),
        None => return None,
    };
    let args = v.get("args").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_str()).map(|v| expand(v, file_root)).collect()).unwrap_or_default();
    let env = v.get("env").and_then(|v| v.as_object()).map(|m| m.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), expand(v, file_root)))).collect()).unwrap_or_default();
    let cwd = v.get("cwd").and_then(|v| v.as_str()).map(|s| expand(s, file_root)).or_else(|| Some(file_root.to_string_lossy().into_owned()));
    let framing = match v.get("framing").and_then(|v| v.as_str()) { Some("lsp") | Some("content-length") => Framing::Lsp, _ => Framing::Newline };
    Some(ServerSpec { name: name.to_string(), command, args, cwd, env, framing, url })
}

pub fn tool_prefix(server: &str) -> String {
    server.replace('-', "_")
}

pub fn prefixed_tool_name(server: &str, tool: &str) -> String {
    let prefix = tool_prefix(server);
    // A tool that already carries its namespace (e.g. `factory__transit_blueprint`
    // mounted from a server named `factory`) must not be re-prefixed into
    // `factory__factory__transit_blueprint`.
    if tool.starts_with(&format!("{prefix}__")) {
        tool.to_string()
    } else {
        format!("{prefix}__{tool}")
    }
}

pub fn split_tool_name(prefixed: &str) -> Option<(String, String)> {
    let (p, tool) = prefixed.split_once("__")?;
    Some((p.replace('_', "-"), tool.to_string()))
}
