use std::collections::HashMap;
use std::sync::Arc;

use agl::agent::Agent;
use serde_json::{json, Value};

use crate::approvals::Approvals;
use crate::cancel::Cancel;
use crate::serve::AppState;

pub const PREFIX: &str = "chat";

static ROUTE_TARGETS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, String>>,
> = std::sync::OnceLock::new();

fn route_targets() -> &'static std::sync::Mutex<std::collections::HashMap<String, String>> {
    ROUTE_TARGETS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

pub fn take_route_target(session: &str) -> Option<String> {
    route_targets().lock().ok()?.remove(session)
}

#[derive(Clone)]
pub struct PendingGoto {
    pub label: String,
    pub summarize: bool,
    pub note: String,
}

static PENDING_GOTOS: std::sync::OnceLock<std::sync::Mutex<HashMap<String, PendingGoto>>> =
    std::sync::OnceLock::new();
static PENDING_LABELS: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Vec<String>>>> =
    std::sync::OnceLock::new();

fn pending_gotos() -> &'static std::sync::Mutex<HashMap<String, PendingGoto>> {
    PENDING_GOTOS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn pending_labels() -> &'static std::sync::Mutex<HashMap<String, Vec<String>>> {
    PENDING_LABELS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

pub fn take_pending_goto(session: &str) -> Option<PendingGoto> {
    pending_gotos().lock().ok()?.remove(session)
}

pub fn has_pending_goto(session: &str) -> bool {
    pending_gotos()
        .lock()
        .ok()
        .is_some_and(|map| map.contains_key(session))
}

fn request_label(session: &str, name: &str) {
    if let Ok(mut map) = pending_labels().lock() {
        map.entry(session.to_string()).or_default().push(name.to_string());
    }
}

pub fn has_pending_label(session: &str) -> bool {
    pending_labels()
        .lock()
        .ok()
        .is_some_and(|map| map.get(session).is_some_and(|list| !list.is_empty()))
}

pub fn take_pending_label(session: &str) -> Option<String> {
    let mut map = pending_labels().lock().ok()?;
    let list = map.get_mut(session)?;
    let label = if list.is_empty() { None } else { Some(list.remove(0)) };
    if list.is_empty() {
        map.remove(session);
    }
    label
}

pub type ExtraTools = Arc<dyn Fn(&mut Agent, &Gate) + Send + Sync>;

#[derive(Clone)]
pub struct Gate {
    pub allow_text: String,
    pub session: String,
    pub approvals: Arc<Approvals>,
    pub stop: Arc<Cancel>,
}

impl Gate {
    fn permits(&self, name: &str, args: &Value) -> Result<(), String> {
        if self.stop.stopped() {
            return Err("stopped".into());
        }
        let cmd = crate::allowlist::command_line(name, args);
        if crate::allowlist::is_allowed(&self.allow_text, name, &cmd)
            || self.approvals.pinned(&self.session, name, &cmd)
        {
            return Ok(());
        }
        let decision = self
            .approvals
            .ask_cancellable(&self.session, name, &cmd, args, &self.stop);
        if !decision.allowed() {
            return Err(format!(
                "denied: `{name}`{} was not approved by the user. \
                 Do not try it again — use a permitted tool, or explain \
                 what you needed it for.",
                if cmd.is_empty() {
                    String::new()
                } else {
                    format!(" with `{cmd}`")
                }
            ));
        }
        if self.stop.stopped() {
            return Err("stopped".into());
        }
        Ok(())
    }
}

pub fn gate_tool(
    agent: &mut Agent,
    name: &str,
    description: &str,
    schema: &Value,
    gate: &Gate,
    body: Box<dyn Fn(&Value) -> Result<String, String> + Send + Sync>,
) -> bool {
    gate_tool_gated(agent, name, name, description, schema, gate, body)
}

pub fn gate_tool_gated(
    agent: &mut Agent,
    display: &str,
    gate_name: &str,
    description: &str,
    schema: &Value,
    gate: &Gate,
    body: Box<dyn Fn(&Value) -> Result<String, String> + Send + Sync>,
) -> bool {
    let gate = gate.clone();
    let name_owned = gate_name.to_string();
    let (properties, required) = crate::mcp::schema_parts(schema);
    agent
        .tool(display, description, properties, required, move |args: &Value| {
            match gate.permits(&name_owned, args) {
                Ok(()) => body(args),
                Err(denied) => Ok(denied),
            }
        })
        .is_ok()
}

pub fn deferred_tool(
    agent: &mut Agent,
    name: &str,
    description: &str,
    schema: &Value,
    gate: &Gate,
    body: Box<dyn Fn(&Value) -> Result<String, String> + Send + Sync>,
) -> bool {
    let gate = gate.clone();
    let gate_name = name.to_string();
    let (properties, required) = crate::mcp::schema_parts(schema);
    agent
        .tool(name, description, properties, required, move |args: &Value| {
            match gate.permits(&gate_name, args) {
                Ok(()) => body(args),
                Err(denied) => Ok(denied),
            }
        })
        .is_ok()
        && agent.end_turn_after(name)
}

static EXTRA: std::sync::OnceLock<ExtraTools> = std::sync::OnceLock::new();

pub fn set_extra_tools(f: ExtraTools) {
    let _ = EXTRA.set(f);
}

fn tool_name(tool: &str) -> String {
    format!("{PREFIX}__{tool}")
}

pub fn tool_name_for(tool: &str) -> String {
    tool_name(tool)
}


pub fn names() -> Vec<String> {
    [
        "sessions_list",
        "sessions_read",
        "sessions_create",
        "sessions_prompt",
        "participants_list",
        "route",
        "label",
        "goto",
    ]
    .iter()
    .map(|t| tool_name(t))
    .collect()
}

#[allow(clippy::too_many_arguments)]
fn one(
    agent: &mut Agent,
    tool: &str,
    description: &str,
    schema: Value,
    enabled: Option<&Vec<String>>,
    allow_text: &str,
    session: &str,
    approvals: &Arc<Approvals>,
    stop: &Arc<Cancel>,
    aliases: Option<&std::collections::HashMap<String, String>>,
    body: Box<dyn Fn(&Value) -> Result<String, String> + Send + Sync>,
) -> bool {
    let gate_name = tool_name(tool);
    let display = crate::agent_loader::resolve_display(agent, aliases, &gate_name);
    if let Some(list) = enabled {
        if !list.iter().any(|e| e == &gate_name || e == &display) {
            return false;
        }
    }
    gate_tool_gated(
        agent,
        &display,
        &gate_name,
        description,
        &schema,
        &Gate {
            allow_text: allow_text.to_string(),
            session: session.to_string(),
            approvals: Arc::clone(approvals),
            stop: Arc::clone(stop),
        },
        body,
    )
}

pub fn register(
    agent: &mut Agent,
    app: &Arc<AppState>,
    enabled: Option<&Vec<String>>,
    allow_text: &str,
    session: &str,
    approvals: Arc<Approvals>,
    stop: Arc<Cancel>,
    aliases: Option<&std::collections::HashMap<String, String>>,
) -> usize {
    let mut n = 0;

    if let Some(extra) = EXTRA.get() {
        extra(
            agent,
            &Gate {
                allow_text: allow_text.to_string(),
                session: session.to_string(),
                approvals: Arc::clone(&approvals),
                stop: Arc::clone(&stop),
            },
        );
    }

    let a = Arc::clone(app);
    if one(
        agent,
        "sessions_list",
        "List the conversations in this workspace, with their metadata: \
         id, title, project, agent, model, status, turn count, context window cap, \
         created/modified times, and how long ago they were modified. \
         Optional `query` filters by title or id.",
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "optional substring to filter titles/ids by" }
            }
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64;
            let mut rows: Vec<Value> = Vec::new();
            for s in a.store.list_meta() {
                let id = s.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
                let title = s
                    .get("title")
                    .filter(|v| crate::session_store::js_truthy(v))
                    .cloned()
                    .unwrap_or_else(|| json!(id.clone()));
                if !query.is_empty() {
                    let hay = format!("{id} {}", title.as_str().unwrap_or_default()).to_lowercase();
                    if !hay.contains(&query) {
                        continue;
                    }
                }
                let created = s.get("createdAt").and_then(Value::as_i64).unwrap_or(0);
                let updated = s.get("updatedAt").and_then(Value::as_i64).unwrap_or(0);
                rows.push(json!({
                    "id": id,
                    "title": title,
                    "project": s.get("project").cloned().unwrap_or(Value::Null),
                    "agent": s.get("agent").cloned().unwrap_or(Value::Null),
                    "model": s.get("model").cloned().unwrap_or(Value::Null),
                    "status": s.get("status").cloned().unwrap_or(Value::Null),
                    "turns": s.get("turns").cloned().unwrap_or(json!(0)),
                    "contextWindow": s.get("contextWindow").cloned().unwrap_or(Value::Null),
                    "createdAt": created,
                    "modifiedAt": updated,
                    "elapsedMs": now.saturating_sub(created),
                    "modifiedMsAgo": now.saturating_sub(updated),
                }));
            }
            Ok(json!({ "sessions": rows }).to_string())
        }),
    ) {
        n += 1;
    }

    let a = Arc::clone(app);
    if one(
        agent,
        "sessions_read",
        "Read one conversation's transcript, with optional pagination. `mode: \
         summary (user prompts and assistant replies only) or detail \
         (everything, including reasoning and tool calls). `offset` (default 0) is \
         the 0-based message index to start from; `limit` (default 0) is the number \
         of messages to return, 0 = all remaining. For long sessions, read in pages \
         (e.g. limit 10-20) and use `totalMessages`/`more` to walk through.",
        json!({
            "type": "object",
            "properties": {
                "sessionId": { "type": "string", "description": "which conversation to read" },
                "mode": { "type": "string", "enum": ["summary", "detail"], "description": "summary (default) or detail" },
                "offset": { "type": "number", "description": "0-based message index to start from (default 0)" },
                "limit": { "type": "number", "description": "number of messages to return (default 0 = all remaining; for long sessions use a small limit e.g. 10-20 and paginate)" }
            },
            "required": ["sessionId"]
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let id = args.get("sessionId").and_then(Value::as_str).unwrap_or("").trim();
            if id.is_empty() {
                return Err("sessionId is required".into());
            }
            let detail = args.get("mode").and_then(Value::as_str) == Some("detail");
            let num = |k: &str| {
                args
                    .get(k)
                    .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| (f.max(0.0)) as u64)))
                    .unwrap_or(0)
            };
            let offset = num("offset");
            let limit = num("limit");
            let rows: Vec<Value> = crate::serve::reconstruct_messages(&a.store, id)
                .into_iter()
                .filter(|r| {
                    detail
                        || matches!(
                            r.get("kind").and_then(Value::as_str),
                            Some("user") | Some("assistant")
                        )
                })
                .collect();
            let total = rows.len() as u64;
            let start_idx = offset.min(total);
            let count = if limit == 0 {
                total - start_idx
            } else {
                limit.min(total - start_idx)
            };
            let page: Vec<Value> = rows
                .into_iter()
                .skip(start_idx as usize)
                .take(count as usize)
                .collect();
            let mode_str = if detail {
                "detail"
            } else {
                "summary"
            };
            let text = json!({
                "sessionId": id,
                "mode": mode_str,
                "totalMessages": total,
                "offset": start_idx,
                "count": count,
                "limit": limit,
                "more": (start_idx + count) < total,
                "messages": page,
            })
                .to_string();
            Ok(text)
        }),
    ) {
        n += 1;
    }

    let a = Arc::clone(app);
    if one(
        agent,
        "sessions_create",
        "Create a new conversation and return its id. When `agent` names a \
         defined agent it is seated in the room (an empty room answers no \
         prompts), and `model` picks the provider:model it starts with.",
        json!({
            "type": "object",
            "properties": {
                "title": { "type": "string" },
                "agent": { "type": "string", "description": "agent definition name" },
                "model": { "type": "string", "description": "provider:model, blank for the agent default" }
            }
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let s = |k: &str| args.get(k).and_then(Value::as_str).map(|v| v.trim().to_string());
            let created = a
                .store
                .create(crate::session_store::NewSession {
                    agent: s("agent"),
                    model: s("model"),
                    title: s("title"),
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let id = created
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let seated = s("agent")
                .filter(|name| !name.is_empty())
                .and_then(|name| a.store.agents().get(&name))
                .and_then(|def| a.store.invite_mentioned_agent(&id, &def))
                .is_some();
            Ok(json!({
                "id": id,
                "seated": seated,
                "created": created,
            })
            .to_string())
        }),
    ) {
        n += 1;
    }

    let a = Arc::clone(app);
    if one(
        agent,
        "sessions_prompt",
        "Enqueue a user prompt for a conversation. The turn runs on its own \
         thread as soon as a model slot is free (it does not run inside \
         this call). Returns immediately with the session id.",
        json!({
            "type": "object",
            "properties": {
                "sessionId": { "type": "string", "description": "which conversation to prompt" },
                "content": { "type": "string", "description": "the user message to submit" },
                "agent": { "type": "string", "description": "agent to address (optional)" },
                "model": { "type": "string", "description": "provider:model (optional)" }
            },
            "required": ["sessionId", "content"]
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let s = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
            let sid = s("sessionId");
            let content = s("content");
            if sid.is_empty() || content.is_empty() {
                return Err("sessionId and content are required".into());
            }
            let Some(sender) = a.prompt_sender.clone() else {
                return Ok(
                    "error: this host does not support submitting prompts to sessions.".into(),
                );
            };
            sender(&sid, content, s("agent"), s("model"));
            Ok(format!("enqueued: the turn for {sid} runs when a model slot is free."))
        }),
    ) {
        n += 1;
    }

    let a = Arc::clone(app);
    if one(
        agent,
        "participants_list",
        "List a conversation's participants — who is in the room. Optional \
         `kind` narrows to \"agent\" or \"human\".",
        json!({
            "type": "object",
            "properties": {
                "sessionId": { "type": "string" },
                "kind": { "type": "string", "enum": ["agent", "human"], "description": "optional filter (human/user are the same seat kind)" }
            },
            "required": ["sessionId"]
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let id = args.get("sessionId").and_then(Value::as_str).unwrap_or("").trim();
            if id.is_empty() {
                return Err("sessionId is required".into());
            }
            let kind = args.get("kind").and_then(Value::as_str).unwrap_or("");
            let want = match kind {
                "human" => "user",
                other => other,
            };
            let rows: Vec<Value> = crate::serve::roster_json(&a.store, id)
                .into_iter()
                .filter(|p| want.is_empty() || p.get("kind").and_then(Value::as_str) == Some(want))
                .collect();
            Ok(json!({ "participants": rows }).to_string())
        }),
    ) {
        n += 1;
    }

    let a = Arc::clone(app);
    let sess = session.to_string();
    if one(
        agent,
        "label",
        "Bookmark the current chat position under a name, so you can return to it later \
         with the goto tool. The label must be unique on the current session branch. \
         Use it to checkpoint known-good states (e.g. before a risky refactor).",
        json!({
            "type": "object",
            "properties": {
                "label": { "type": "string", "description": "Name for this bookmark; must be unique on the current branch." }
            },
            "required": ["label"]
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let name = args
                .get("label")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("`label` is required")?;
            let existing: Vec<String> = a
                .store
                .branch_labels(&sess)
                .into_iter()
                .map(|(label, _)| label)
                .collect();
            if existing.iter().any(|label| label == name) {
                return Err(format!(
                    "Label \"{name}\" already exists on this session branch. Existing labels: {}. Choose a unique label and try again.",
                    if existing.is_empty() {
                        "(none)".to_string()
                    } else {
                        existing.join(", ")
                    }
                ));
            }
            request_label(&sess, name);
            Ok(format!(
                "Labeled current position as \"{name}\". Please acknowledge that the label was created successfully."
            ))
        }),
    ) {
        n += 1;
    }

    let a = Arc::clone(app);
    let sess = session.to_string();
    if one(
        agent,
        "goto",
        "Rewind the conversation to a bookmark created with the label tool. All turns after \
         that position drop out of the model's context (they stay in the session file, \
         reachable via /tree). Set summarize=true to keep a short AI recap of the abandoned \
         turns. After the jump, your note is delivered as a user message so you continue \
         working from the checkpoint. Rewinds the conversation only — file edits, git state, \
         and running processes are NOT reverted. This ends the current turn; do no further \
         work after calling it.",
        json!({
            "type": "object",
            "properties": {
                "label": { "type": "string", "description": "Name of the bookmark to jump back to." },
                "summarize": {
                    "type": "boolean",
                    "description": "Keep a short AI summary of the abandoned turns in context."
                },
                "note": {
                    "type": "string",
                    "description": "Instructions delivered as a user message after the jump so the agent continues from the checkpoint (e.g. the next task in a loop). Defaults to a generic continue prompt."
                }
            },
            "required": ["label"]
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let name = args
                .get("label")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("`label` is required")?;
            if a.store.label_target(&sess, name).is_none() {
                let known: Vec<String> = a.store.labels(&sess).into_iter().map(|(l, _)| l).collect();
                let known = if known.is_empty() { "(none)".to_string() } else { known.join(", ") };
                return Err(format!("No label named \"{name}\". Known labels: {known}"));
            }
            let summarize = args.get("summarize").and_then(Value::as_bool).unwrap_or(false);
            let note = args
                .get("note")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            if let Ok(mut map) = pending_gotos().lock() {
                map.insert(
                    sess.clone(),
                    PendingGoto {
                        label: name.to_string(),
                        summarize,
                        note: note.clone(),
                    },
                );
            }
            Ok(format!(
                "Jump to \"{name}\" queued — the conversation rewinds when this turn ends{}. Then {}. Do not do any more work: further turns will be pruned from context.",
                if summarize { " (abandoned turns will be summarized first)" } else { "" },
                if note.is_empty() {
                    "a continue prompt will arrive as a user message".to_string()
                } else {
                    format!("your note will arrive as a user message: \"{note}\"")
                }
            ))
        }),
    ) {
        n += 1;
        agent.end_turn_after(&crate::agent_loader::resolve_display(
            agent,
            aliases,
            &tool_name("goto"),
        ));
    }

    let a = Arc::clone(app);
    let sess = session.to_string();
    if one(
        agent,
        "route",
        "Route the current conversation turn to another active agent participant.",
        json!({
            "type": "object",
            "properties": {
                "agent": { "type": "string", "description": "handle or name of the agent participant who should receive the turn" }
            },
            "required": ["agent"]
        }),
        enabled,
        allow_text,
        session,
        &approvals,
        &stop,
        aliases,
        Box::new(move |args: &Value| {
            let raw = args.get("agent").and_then(Value::as_str).unwrap_or("").trim();
            let target = raw.trim_start_matches('@').trim().to_lowercase();
            if target.is_empty() {
                return Err("agent is required".into());
            }
            let Some(def) = a.store.agents().get(&target) else {
                return Err(format!("no agent named {raw:?}"));
            };
            let roster = a.store.participants(&sess);
            let is_participant = roster.iter().any(|p| {
                p.is_agent()
                    && p.active
                    && (p.handle.eq_ignore_ascii_case(&target)
                        || p.agent_name
                            .as_deref()
                            .is_some_and(|n| n.eq_ignore_ascii_case(&def.name)))
            });
            if !is_participant {
                return Err(format!(
                    "agent {raw:?} is not an active participant in this conversation"
                ));
            }
            route_targets()
                .lock()
                .map_err(|e| e.to_string())?
                .insert(sess.clone(), def.name.to_ascii_lowercase());
            Ok(format!("routed to @{}", def.name.to_ascii_lowercase()))
        }),
    ) {
        n += 1;
        agent.end_turn_after(&crate::agent_loader::resolve_display(
            agent,
            aliases,
            &tool_name("route"),
        ));
    }

    crate::harness::prune_tools(agent, allow_text, enabled, aliases);
    n
}
