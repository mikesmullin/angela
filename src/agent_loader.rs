use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};



#[derive(Debug, Clone)]
pub struct AgentDef {
    pub name: String,
    pub description: String,
    pub model: String,
    pub reasoning_effort: String,
    /// Model dependencies (PLAN RUNTIME "Model references"): explicit
    /// `local:<alias>` / `<provider>:<alias>` refs with optional fallback
    /// chains and `optional` flags. Parsed leniently — bare strings stay
    /// valid.
    pub models: Vec<ModelDep>,
    pub context_window: Option<u64>,
    pub env: BTreeMap<String, String>,
    pub mcp: Vec<String>,
    pub allowlist: String,
    pub tools_enabled: Option<Vec<String>>,
    pub parallel_tools: bool,
    pub soul: String,
    pub goals: String,
    pub memory: String,
    pub engagement: String,
    pub starters: Vec<Value>,
    pub id: Option<i64>,
    pub avatar: Option<String>,
    pub accent_color: Option<String>,
    pub icon: Option<String>,
    pub max_turns: Option<u32>,
    pub file: Option<String>,
    pub containerfile: String,
    pub isolation: String,
    pub aliases: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engagement {
    Invoked,
    Relevant,
    Engaged,
}

impl Engagement {
    pub fn parse(s: &str) -> Engagement {
        match s.trim().to_ascii_lowercase().as_str() {
            "relevant" => Engagement::Relevant,
            "engaged" | "always" => Engagement::Engaged,
            _ => Engagement::Invoked,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Engagement::Invoked => "invoked",
            Engagement::Relevant => "relevant",
            Engagement::Engaged => "engaged",
        }
    }
}

pub const ENGAGEMENTS: &[&str] = &["invoked", "relevant", "engaged"];

impl Default for AgentDef {
    fn default() -> Self {
        AgentDef {
            name: String::new(),
            description: String::new(),
            model: String::new(),
            reasoning_effort: String::new(),
            models: Vec::new(),
            context_window: None,
            env: BTreeMap::new(),
            mcp: Vec::new(),
            allowlist: String::new(),
            tools_enabled: None,
                parallel_tools: true,
            soul: String::new(),
            goals: String::new(),
            memory: String::new(),
            engagement: "engaged".into(),
            starters: Vec::new(),
            id: None,
            avatar: None,
            accent_color: None,
            icon: None,
            max_turns: None,
            containerfile: String::new(),
            isolation: "host".into(),
            aliases: String::new(),
            file: None,
        }
    }
}

impl AgentDef {
    pub fn engagement(&self) -> Engagement {
        Engagement::parse(&self.engagement)
    }

    pub fn system_prompt(&self) -> String {
        self.system_prompt_with_appendage("")
    }

    pub fn system_prompt_with_appendage(&self, appendage: &str) -> String {
        let mut out = self.soul.trim().to_string();
        let extra = appendage.trim();
        if !extra.is_empty() {
            if !out.is_empty() { out.push_str("\n\n"); }
            out.push_str(extra);
        }
        let goals = self.goals.trim();
        if !goals.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("## Goals\n\n");
            out.push_str(goals);
        }
        let memory = self.memory.trim();
        if !memory.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str("## Memory\n\nWhat you have learned so far:\n\n");
            out.push_str(memory);
        }
        out
    }

    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "model": self.model,
            "reasoning": self.reasoning_effort,
            "models": self.models,
            "contextWindow": self.context_window,
            "env": self.env,
            "mcp": self.mcp,
            "allowlist": self.allowlist,
            "toolsEnabled": self.tools_enabled,
            "parallelTools": self.parallel_tools,
            "soul": self.soul,
            "goals": self.goals,
            "memory": self.memory,
            "engagement": self.engagement,
            "starters": self.starters,
            "avatar": self.avatar,
            "accentColor": self.accent_color,
            "icon": self.icon,
            "maxTurns": self.max_turns,
            "containerFile": if self.containerfile.is_empty() {
                None
            } else {
                Some(self.containerfile.clone())
            },
            "isolation": self.isolation,
            "aliases": self.aliases,
            "agentFile": self.file,
        })
    }
}

pub const DEFAULT_ACCENT: &str = "#a78bfa";

pub const DEFAULT_ICON: &str = "robot";

pub fn normalize_icon(raw: &str) -> Option<String> {
    let lower = raw.trim().to_ascii_lowercase();
    let mut t = lower.trim();
    t = t.strip_prefix("ph ").unwrap_or(t).trim();
    t = t.strip_prefix("ph-").unwrap_or(t);
    t = t.trim_matches('-');
    if t == "hard-hats" {
        t = "hard-hat";
    }
    if t.is_empty() || t.len() > 64 {
        return None;
    }
    if !t
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return None;
    }
    Some(t.to_string())
}

pub const MAX_TURNS_CEILING: u32 = 1000;

pub fn normalize_max_turns(raw: Option<&Value>) -> Option<u32> {
    let n = match raw? {
        Value::Number(n) => n.as_f64()?,
        Value::String(t) => t.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    if !n.is_finite() || n < 0.0 {
        return None;
    }
    if n == 0.0 {
        return Some(0);
    }
    Some((n as u32).min(MAX_TURNS_CEILING))
}

pub fn normalize_hex(raw: &str) -> Option<String> {
    let t = raw.trim().trim_start_matches('#');
    if t.is_empty() {
        return None;
    }
    if !t.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    match t.len() {
        3 => {
            let mut out = String::from("#");
            for c in t.chars() {
                out.push(c.to_ascii_lowercase());
                out.push(c.to_ascii_lowercase());
            }
            Some(out)
        }
        6 => Some(format!("#{}", t.to_ascii_lowercase())),
        _ => None,
    }
}

pub fn expand_env(input: &str) -> String {
    expand_depth(input, 0)
}

fn expand_depth(input: &str, depth: usize) -> String {
    if depth > 8 || !input.contains("${") {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let b: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < b.len() {
        if b[i] == '$' && i + 1 < b.len() && b[i + 1] == '{' {
            let mut depth_br = 1;
            let mut j = i + 2;
            while j < b.len() && depth_br > 0 {
                if b[j] == '{' {
                    depth_br += 1;
                } else if b[j] == '}' {
                    depth_br -= 1;
                    if depth_br == 0 {
                        break;
                    }
                }
                j += 1;
            }
            if depth_br != 0 {
                out.push(b[i]);
                i += 1;
                continue;
            }
            let inner: String = b[i + 2..j].iter().collect();
            let (name, fallback) = match inner.split_once(":-") {
                Some((n, f)) => (n.trim().to_string(), Some(f.to_string())),
                None => (inner.trim().to_string(), None),
            };
            let value = std::env::var(&name).ok().filter(|v| !v.is_empty());
            match value {
                Some(v) => out.push_str(&v),
                None => {
                    if let Some(f) = fallback {
                        out.push_str(&expand_depth(&f, depth + 1));
                    }
                }
            }
            i = j + 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

fn s(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(x)) => expand_env(x),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        _ => String::new(),
    }
}

/// One entry of an agent's `models` dependency list: an explicit reference
/// (`local:<alias>` or `<provider>:<alias>`), an optional fallback preference
/// chain, and an `optional` flag (PLAN RUNTIME Q6/Q9 — a failed required dep
/// fails the turn; `optional: true` deps let it continue).
///
/// Wire shape is lenient both ways: a bare string is a dep with no fallbacks
/// and `optional: false`; an object `{"ref": "…", "fallback": [...],
/// "optional": bool}` carries the rest. Serialization keeps bare deps as
/// plain strings so stored rows and API consumers keep the simple shape.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDep {
    pub reference: String,
    pub fallbacks: Vec<String>,
    pub optional: bool,
}

impl ModelDep {
    pub fn is_local(&self) -> bool {
        self.reference.starts_with("local:")
    }

    /// The local preset alias this dep needs started (`local:<alias>` →
    /// `<alias>`).
    pub fn local_alias(&self) -> Option<String> {
        self.reference
            .strip_prefix("local:")
            .filter(|a| !a.is_empty())
            .map(str::to_string)
    }

    /// Reference + fallback preference chain — what aigw sees in the
    /// `x-aigw-model` header for completions served by this dep.
    pub fn prefs(&self) -> Vec<String> {
        let mut out = vec![self.reference.clone()];
        out.extend(self.fallbacks.iter().cloned());
        out
    }
}

impl serde::Serialize for ModelDep {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.fallbacks.is_empty() && !self.optional {
            return serializer.serialize_str(&self.reference);
        }
        use serde::ser::SerializeMap;
        let mut m = serializer.serialize_map(Some(3))?;
        m.serialize_entry("ref", &self.reference)?;
        if !self.fallbacks.is_empty() {
            m.serialize_entry("fallback", &self.fallbacks)?;
        }
        m.serialize_entry("optional", &self.optional)?;
        m.end()
    }
}

fn dep_from_string(t: &str) -> Option<ModelDep> {
    let t = expand_env(t).trim().to_string();
    if t.is_empty() || t.starts_with('#') {
        return None;
    }
    Some(ModelDep { reference: t, fallbacks: Vec::new(), optional: false })
}

/// Parse a `models` value leniently: a JSON array of strings and/or
/// `{"ref", "fallback", "optional"}` objects, or a newline-separated string
/// of bare references (comments and blank lines ignored). Strings go through
/// env expansion like every other string list.
pub fn model_deps(v: Option<&Value>) -> Vec<ModelDep> {
    let items: Vec<&Value> = match v {
        Some(Value::Array(a)) => a.iter().collect(),
        Some(Value::String(_)) => {
            let text = v.and_then(Value::as_str).unwrap_or_default();
            return expand_env(text)
                .lines()
                .filter_map(dep_from_string)
                .collect();
        }
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for item in items {
        match item {
            Value::String(t) => {
                if let Some(d) = dep_from_string(t) {
                    out.push(d);
                }
            }
            Value::Object(o) => {
                let reference = o
                    .get("ref")
                    .or_else(|| o.get("reference"))
                    .and_then(Value::as_str)
                    .and_then(|s| dep_from_string(s).map(|d| d.reference));
                let Some(reference) = reference else { continue };
                let fallbacks = o
                    .get("fallback")
                    .or_else(|| o.get("fallbacks"))
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|f| Value::as_str(f).and_then(|s| {
                                let s = expand_env(s).trim().to_string();
                                (!s.is_empty()).then_some(s)
                            }))
                            .collect()
                    })
                    .unwrap_or_default();
                let optional = o.get("optional").and_then(Value::as_bool).unwrap_or(false);
                out.push(ModelDep { reference, fallbacks, optional });
            }
            _ => {}
        }
    }
    out
}

/// For the agent store: parse the `models` column (JSON text).
pub fn model_deps_from_json_text(text: Option<String>) -> Vec<ModelDep> {
    let Some(text) = text.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    model_deps(Some(&v))
}

pub fn with_model_dep(model: &str, deps: &[ModelDep]) -> Vec<ModelDep> {
    let mut out = deps.to_vec();
    let m = model.trim();
    if m.starts_with("local:")
        && !m.strip_prefix("local:").unwrap_or("").is_empty()
        && !out.iter().any(|d| d.reference == m)
    {
        out.push(ModelDep {
            reference: m.to_string(),
            fallbacks: Vec::new(),
            optional: false,
        });
    }
    out
}

/// Local preset aliases an agent's dep list needs started, deduped, in order.
pub fn local_dep_aliases(models: &[ModelDep]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for d in models {
        if let Some(a) = d.local_alias() {
            if !out.contains(&a) {
                out.push(a);
            }
        }
    }
    out
}

fn string_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str().map(|t| expand_env(t)))
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        Some(Value::String(text)) => expand_env(text)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect(),
        _ => Vec::new(),
    }
}

pub fn from_json(name_hint: &str, v: &Value, file: Option<String>) -> AgentDef {
    let o = v.as_object().cloned().unwrap_or_default();
    let get = |k: &str| o.get(k);
    let mut def = AgentDef {
        name: {
            let n = s(get("name"));
            if n.is_empty() {
                name_hint.to_string()
            } else {
                n
            }
        },
        description: s(get("description")),
        model: s(get("model")),
        reasoning_effort: s(get("reasoning").or_else(|| get("reasoningEffort")).or_else(|| get("reasoning_effort"))),
        models: model_deps(get("models")),
        context_window: get("contextWindow")
            .or_else(|| o.get("context_window"))
            .and_then(|x| x.as_u64()),
        env: get("env")
            .and_then(|e| e.as_object())
            .map(|m| {
                m.iter()
                    .map(|(k, val)| (k.clone(), s(Some(val))))
                    .collect()
            })
            .unwrap_or_default(),
        mcp: string_list(get("mcp")),
        allowlist: s(get("allowlist")),
        tools_enabled: match get("toolsEnabled").or_else(|| o.get("tools_enabled")) {
            None | Some(Value::Null) => None,
            other => {
                let list = string_list(other);
                if list.is_empty() {
                    None
                } else {
                    Some(list)
                }
            }
        },
        parallel_tools: get("parallel_tools")
            .or_else(|| o.get("parallelTools"))
            .and_then(|x| x.as_bool())
            .unwrap_or(true),
        soul: {
            let v = s(get("soul"));
            if v.is_empty() { s(get("system")) } else { v }
        },
        goals: s(get("goals")),
        memory: s(get("memory")),
        engagement: match get("engagement") {
            Some(v) if !s(Some(v)).trim().is_empty() => {
                Engagement::parse(&s(Some(v))).as_str().to_string()
            }
            _ => AgentDef::default().engagement,
        },
        starters: get("starters")
            .and_then(|x| x.as_array())
            .cloned()
            .unwrap_or_default(),
        id: get("id").and_then(|x| x.as_i64()),
        avatar: {
            let a = s(get("avatar"));
            if a.is_empty() { None } else { Some(a) }
        },
        accent_color: normalize_hex(&s(get("accentColor").or_else(|| o.get("accent_color")))),
        icon: normalize_icon(&s(get("icon"))),
        max_turns: normalize_max_turns(get("maxTurns").or_else(|| o.get("max_turns"))),
        containerfile: s(get("containerFile").or_else(|| o.get("containerfile"))),
        isolation: {
            let raw = s(get("isolation")).trim().to_ascii_lowercase();
            if raw == "sandbox" || raw == "host" {
                raw
            } else if s(get("containerFile").or_else(|| o.get("containerfile"))).trim().is_empty() {
                "host".into()
            } else {
                "sandbox".into()
            }
        },
        aliases: s(get("aliases")),
        file,
    };
    let mut seen = Vec::new();
    def.models.retain(|d| {
        if d.reference.is_empty() || seen.contains(&d.reference) {
            false
        } else {
            seen.push(d.reference.clone());
            true
        }
    });
    def
}


pub fn parse_tool_aliases(text: &str) -> HashMap<String, String> {
    let mut map: HashMap<String, String> = HashMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((real, alias)) = line.split_once(':') else { continue };
        let real = real.trim().to_string();
        let alias = alias.trim().to_string();
        if real.is_empty() || alias.is_empty() {
            continue;
        }
        let valid = |s: &str| {
            s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        if !valid(&real) || !valid(&alias) {
            continue;
        }
        map.entry(real).or_insert(alias);
    }
    map
}

impl AgentDef {
    pub fn tool_aliases(&self) -> HashMap<String, String> {
        parse_tool_aliases(&self.aliases)
    }

    pub fn tool_acl(&self) -> Option<HashMap<String, String>> {
        let text = self.aliases.trim();
        if text.is_empty() {
            return None;
        }
        let parsed: Value = serde_json::from_str(text).ok()?;
        let obj = parsed.as_object()?;
        let mut out = HashMap::new();
        for (name, value) in obj {
            let acl = value.as_str()?;
            if name.trim().is_empty() || !acl_valid(acl) {
                return None;
            }
            out.insert(name.clone(), acl.to_string());
        }
        Some(out)
    }
}

pub const ACL_NONE: &str = "none";
pub const ACL_ALWAYS: &str = "always";
pub const ACL_ASK: &str = "ask";
pub const ACL_ASK_MARKER: &str = "# include: ";

fn acl_valid(value: &str) -> bool {
    value == ACL_NONE || value == ACL_ALWAYS || value == ACL_ASK
}

pub fn acl_included(acl: &HashMap<String, String>) -> Vec<String> {
    let mut out: Vec<String> = acl
        .iter()
        .filter(|(_, value)| value.as_str() != ACL_NONE)
        .map(|(name, _)| name.clone())
        .collect();
    out.sort();
    out
}

pub fn acl_allowlist(acl: &HashMap<String, String>) -> String {
    let mut always: Vec<String> = Vec::new();
    let mut ask: Vec<String> = Vec::new();
    for (name, value) in acl {
        match value.as_str() {
            ACL_ALWAYS => always.push(name.clone()),
            ACL_ASK => ask.push(name.clone()),
            _ => {}
        }
    }
    always.sort();
    ask.sort();
    let mut rules = always;
    rules.extend(ask.into_iter().map(|name| format!("{ACL_ASK_MARKER}{name}")));
    rules.join("\n")
}

pub fn resolve_display(
    agent: &agl::agent::Agent,
    aliases: Option<&HashMap<String, String>>,
    real: &str,
) -> String {
    if let Some(aliases) = aliases {
        if let Some(alias) = aliases.get(real) {
            if !alias.is_empty() && !agent.tools.contains_key(alias) {
                return alias.clone();
            }
        }
    }
    real.to_string()
}

fn agent_dirs(project_root: &Path) -> Vec<PathBuf> {
    vec![
        crate::project::agents_dir(project_root),
        project_root.join("agents"),
    ]
}

pub fn load_file(project_root: &Path, name: &str) -> Option<AgentDef> {
    if name.is_empty() || name.contains('/') || name.contains("..") {
        return None;
    }
    for dir in agent_dirs(project_root) {
        let p = dir.join(format!("{name}.json"));
        if let Ok(text) = std::fs::read_to_string(&p) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                return Some(from_json(name, &v, Some(p.to_string_lossy().into_owned())));
            }
        }
    }
    None
}

pub fn list_files(project_root: &Path) -> Vec<AgentDef> {
    let mut out: Vec<AgentDef> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for dir in agent_dirs(project_root) {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in rd.filter_map(|e| e.ok()) {
            let fname = e.file_name().to_string_lossy().to_string();
            let Some(stem) = fname.strip_suffix(".json") else {
                continue;
            };
            if seen.contains(&stem.to_string()) {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(e.path()) {
                if let Ok(v) = serde_json::from_str::<Value>(&text) {
                    seen.push(stem.to_string());
                    out.push(from_json(
                        stem,
                        &v,
                        Some(e.path().to_string_lossy().into_owned()),
                    ));
                }
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn default_agent() -> AgentDef {
    AgentDef {
        name: "default".into(),
        description: "Local coding assistant (file-io + term-local)".into(),
        mcp: vec!["file-io".into(), "term-local".into()],
        soul: "You are a coding assistant with access to the local project.\n\
                 Use the tools to list, read, search and edit files, and to run \
                 shell commands, rather than guessing. Be concise and concrete, \
                 and use Markdown."
            .into(),
        ..Default::default()
    }
}

pub fn default_system_prompt() -> String {
    default_agent().system_prompt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_string_and_object_deps() {
        let v = json!([
            "local:liquid-450m",
            {"ref": "local:qwen4-35b-a3b-strata", "fallback": ["openrouter:deepseek"], "optional": false},
            {"reference": "local:paddleocr", "optional": true}
        ]);
        let deps = model_deps(Some(&v));
        assert_eq!(deps.len(), 3);
        assert_eq!(deps[0].reference, "local:liquid-450m");
        assert!(deps[0].fallbacks.is_empty());
        assert!(!deps[0].optional);
        assert_eq!(deps[1].reference, "local:qwen4-35b-a3b-strata");
        assert_eq!(deps[1].fallbacks, vec!["openrouter:deepseek"]);
        assert_eq!(deps[2].reference, "local:paddleocr");
    }

    #[test]
    fn parses_multiline_string_deps() {
        let v = json!("# comment\nlocal:one\n\nlocal:two\n");
        let deps = model_deps(Some(&v));
        assert_eq!(deps.len(), 2);
        assert_eq!(deps[0].reference, "local:one");
        assert_eq!(deps[1].reference, "local:two");
    }

    #[test]
    fn serializes_bare_as_string_and_rich_as_object() {
        let deps = vec![
            ModelDep { reference: "local:a".into(), fallbacks: vec![], optional: false },
            ModelDep {
                reference: "local:b".into(),
                fallbacks: vec!["openrouter:x".into()],
                optional: false,
            },
        ];
        let v = json!(deps);
        assert_eq!(v[0], json!("local:a"));
        assert_eq!(v[1]["ref"], json!("local:b"));
        assert_eq!(v[1]["fallback"], json!(["openrouter:x"]));
        assert_eq!(v[1]["optional"], json!(false));
    }

    #[test]
    fn from_json_dedupes_by_reference() {
        let v = json!({
            "name": "t",
            "models": ["local:a", "local:a", {"ref": "local:b"}]
        });
        let def = from_json("hint", &v, None);
        let refs: Vec<&str> = def.models.iter().map(|d| d.reference.as_str()).collect();
        assert_eq!(refs, vec!["local:a", "local:b"]);
    }

    #[test]
    fn local_alias_extraction() {
        assert_eq!(dep("local:x").local_alias().as_deref(), Some("x"));
        assert_eq!(dep("openrouter:x").local_alias(), None);
        assert!(dep("local:x").is_local());
        assert!(!dep("openrouter:x").is_local());
    }

    fn dep(reference: &str) -> ModelDep {
        ModelDep {
            reference: reference.into(),
            fallbacks: vec![],
            optional: false,
        }
    }
}
