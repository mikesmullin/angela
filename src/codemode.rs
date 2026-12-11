use std::collections::BTreeMap;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use agl::agent::{Agent, ToolHandler};
use rquickjs::{Context, Function, Object, Runtime};
use serde_json::{json, Value as Json};

use crate::allowlist;
use crate::approvals::Approvals;
use crate::cancel::Cancel;

pub const TOOL_NAME: &str = "codemode";

const MEMORY_LIMIT_BYTES: usize = 256 * 1024 * 1024;
const STACK_LIMIT_BYTES: usize = 1024 * 1024;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_TIMEOUT: Duration = Duration::from_secs(110);
const MAX_SOURCE_BYTES: usize = 100 * 1024;
const MAX_CALLS: usize = 256;
const CONSOLE_TAIL_LINES: usize = 200;
const MAX_EMIT_CHARS: usize = 16 * 1024 * 1024;
const MAX_RENDER_CHARS: usize = 48 * 1024;
const POLL: Duration = Duration::from_millis(2);

const PRELUDE: &str = r#"
(function () {
  'use strict';

  const isRef = (v) => v !== null && (typeof v === 'object' || typeof v === 'function');
  const frozen = new Set();
  const freezeDeep = (obj, depth) => {
    if (!isRef(obj) || frozen.has(obj)) return;
    frozen.add(obj);
    if (depth < 8) {
      let names;
      try { names = Object.getOwnPropertyNames(obj); } catch (e) { names = []; }
      for (let i = 0; i < names.length; i++) {
        let desc;
        try { desc = Object.getOwnPropertyDescriptor(obj, names[i]); } catch (e) { continue; }
        if (desc && 'value' in desc && isRef(desc.value)) freezeDeep(desc.value, depth + 1);
      }
    }
    try { Object.freeze(obj); } catch (e) {}
  };
  const watch = [
    'Object', 'Array', 'String', 'Number', 'Boolean', 'Math', 'JSON', 'Date', 'RegExp',
    'Error', 'TypeError', 'RangeError', 'ReferenceError', 'SyntaxError', 'EvalError',
    'URIError', 'Promise', 'Map', 'Set', 'WeakMap', 'WeakSet', 'Symbol', 'Reflect', 'Proxy',
    'ArrayBuffer', 'DataView', 'Uint8Array', 'Int8Array', 'Uint16Array', 'Int16Array',
    'Uint32Array', 'Int32Array', 'Float32Array', 'Float64Array', 'BigInt64Array', 'BigUint64Array'
  ];
  for (let i = 0; i < watch.length; i++) {
    const g = globalThis[watch[i]];
    if (g !== undefined) freezeDeep(g, 0);
  }

  const call = globalThis.__call;
  const emit = globalThis.__emit;
  const finish = globalThis.__finish;
  const spec = JSON.parse(globalThis.__TOOLS_SPEC || '[]');
  const known = spec.map((t) => t.name);
  let nextId = 1;
  const pending = new Map();
  let finished = false;

  const jsonText = (value) => {
    if (value === undefined) return 'undefined';
    try {
      const t = JSON.stringify(value);
      return t === undefined ? String(value) : t;
    } catch (e) { return String(value); }
  };

  const done = (ok, body) => {
    if (finished) return;
    finished = true;
    finish(ok, JSON.stringify(body));
  };

  const caller = (name) => (...args) => {
    const id = nextId++;
    call(id, name, args.length === 0 ? '{}' : jsonText(args.length === 1 ? args[0] : args));
    return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
  };
  const base = Object.create(null);
  for (let i = 0; i < known.length; i++) base[known[i]] = caller(known[i]);
  const tools = new Proxy(base, {
    get(target, prop) {
      if (prop in target) return target[prop];
      const name = String(prop);
      if (typeof prop === 'symbol') return undefined;
      throw new Error("Unknown tool '" + name + "'. Available tools: " + known.join(', ') + ".");
    }
  });

  const line = (...args) => emit('console', args.map((a) => (typeof a === 'string' ? a : jsonText(a))).join(' '));

  globalThis.tools = tools;
  globalThis.ALL_TOOLS = Object.freeze(spec.map((t) => Object.freeze({ name: t.name, description: t.description })));
  globalThis.console = Object.freeze({ log: line, info: line, warn: line, error: line, debug: line });
  globalThis.text = (value) => emit('text', typeof value === 'string' ? value : jsonText(value));
  globalThis.exit = () => { done(true, { value: null }); throw new Error('__codemode_exit__'); };

  return {
    settle(id, ok, payloadJson, error) {
      const entry = pending.get(id);
      if (!entry) return;
      pending.delete(id);
      if (ok) {
        let value;
        try { value = JSON.parse(payloadJson); } catch (e) { value = payloadJson; }
        entry.resolve(value);
      } else {
        entry.reject(new Error(String(error)));
      }
    },
    pending() { return pending.size; },
    async run(fn) {
      let value;
      try {
        value = await fn(globalThis.tools, globalThis.console);
      } catch (e) {
        if (e && e.message === '__codemode_exit__') return;
        const msg = e && typeof e === 'object' && e.name && e.message
          ? e.name + ': ' + e.message
          : String(e);
        done(false, { error: msg });
        return;
      }
      if (value === undefined) { done(true, { value: null }); return; }
      let safe;
      try { safe = JSON.parse(JSON.stringify(value)); } catch (e) { safe = undefined; }
      if (safe === undefined) { done(false, { error: 'The script return value is not JSON-serializable' }); return; }
      done(true, { value: safe });
    }
  };
})()
"#;

struct HostCall {
    id: u64,
    name: String,
    args: Json,
}

struct HostReply {
    id: u64,
    ok: bool,
    payload: String,
    error: String,
}

pub struct CallRecord {
    pub name: String,
    pub status: &'static str,
    pub duration: Duration,
}

pub struct Outcome {
    pub ok: bool,
    pub value: Json,
    pub error: Option<String>,
    pub texts: Vec<String>,
    pub console: Vec<String>,
    pub calls: Vec<CallRecord>,
    pub wall: Duration,
}


fn exception_message(ctx: &rquickjs::Ctx<'_>, err: &rquickjs::Error) -> String {
    if matches!(err, rquickjs::Error::Exception) {
        let caught = ctx.catch();
        if let Some(ex) = caught.as_exception() {
            let name = ex.as_object().get::<_, String>("name").unwrap_or_default();
            let message = ex.message().unwrap_or_default();
            return match (name.trim().is_empty(), message.trim().is_empty()) {
                (true, true) => "script error".to_string(),
                (true, false) => message,
                (false, true) => name,
                (false, false) => format!("{name}: {message}"),
            };
        }
        return "script error".to_string();
    }
    err.to_string()
}

pub fn run(
    code: &str,
    spec: &[(String, String)],
    table: Arc<BTreeMap<String, ToolHandler>>,
    timeout: Duration,
    stop: Arc<Cancel>,
) -> Outcome {
    let started = Instant::now();
    let deadline = started + timeout;
    let mut outcome = Outcome {
        ok: false,
        value: Json::Null,
        error: None,
        texts: Vec::new(),
        console: Vec::new(),
        calls: Vec::new(),
        wall: Duration::ZERO,
    };

    let rt = match Runtime::new() {
        Ok(rt) => rt,
        Err(e) => {
            outcome.error = Some(format!("could not start the script sandbox: {e}"));
            return outcome;
        }
    };
    rt.set_memory_limit(MEMORY_LIMIT_BYTES);
    rt.set_max_stack_size(STACK_LIMIT_BYTES);
    let interrupt_stop = Arc::clone(&stop);
    rt.set_interrupt_handler(Some(Box::new(move || {
        interrupt_stop.stopped() || Instant::now() > deadline
    })));
    let ctx = match Context::full(&rt) {
        Ok(ctx) => ctx,
        Err(e) => {
            outcome.error = Some(format!("could not start the script sandbox: {e}"));
            return outcome;
        }
    };

    let (call_tx, call_rx): (Sender<HostCall>, Receiver<HostCall>) = channel();
    let (reply_tx, reply_rx): (Sender<HostReply>, Receiver<HostReply>) = channel();
    let terminal: Arc<Mutex<Option<(bool, Json)>>> = Arc::new(Mutex::new(None));
    let texts: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let console: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let finished: Arc<Mutex<bool>> = Arc::new(Mutex::new(false));

    let mut timed_out = false;
    let mut stalled = false;
    let mut stopped = false;
    let mut order: Vec<u64> = Vec::new();
    let mut records: std::collections::HashMap<u64, CallRecord> = std::collections::HashMap::new();

    let driver = ctx.with(|ctx| -> Result<(), String> {
        let spec_json = serde_json::to_string(
            &spec
                .iter()
                .map(|(n, d)| json!({ "name": n, "description": d }))
                .collect::<Vec<_>>(),
        )
        .unwrap_or_else(|_| "[]".to_string());
        ctx.globals()
            .set("__TOOLS_SPEC", spec_json)
            .map_err(|e| e.to_string())?;

        let sender = call_tx.clone();
        let call_fn = Function::new(ctx.clone(), move |id: f64, name: String, args_json: String| {
            let parsed: Json = serde_json::from_str(&args_json).unwrap_or_else(|_| json!({}));
            let _ = sender.send(HostCall {
                id: id as u64,
                name,
                args: parsed,
            });
        })
        .map_err(|e| e.to_string())?;
        ctx.globals().set("__call", call_fn).map_err(|e| e.to_string())?;

        let texts_hook = Arc::clone(&texts);
        let console_hook = Arc::clone(&console);
        let emitted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let emitted_hook = Arc::clone(&emitted);
        let emit_fn = Function::new(ctx.clone(), move |kind: String, text: String| {
            let size = text.len();
            let total = emitted_hook.fetch_add(size, std::sync::atomic::Ordering::Relaxed) + size;
            if total > MAX_EMIT_CHARS {
                return;
            }
            let target = if kind == "console" { &console_hook } else { &texts_hook };
            if let Ok(mut v) = target.lock() {
                v.push(text);
            }
        })
        .map_err(|e| e.to_string())?;
        ctx.globals().set("__emit", emit_fn).map_err(|e| e.to_string())?;

        let sink = Arc::clone(&terminal);
        let finish_fn = Function::new(ctx.clone(), move |ok: bool, body: String| {
            let parsed: Json = serde_json::from_str(&body).unwrap_or_else(|_| json!({}));
            if let Ok(mut slot) = sink.lock() {
                if slot.is_none() {
                    *slot = Some((ok, parsed));
                }
            }
        })
        .map_err(|e| e.to_string())?;
        ctx.globals().set("__finish", finish_fn).map_err(|e| e.to_string())?;

        let api: Object = ctx.eval(PRELUDE).map_err(|e| exception_message(&ctx, &e))?;
        let settle: Function = api.get("settle").map_err(|e| e.to_string())?;
        let run_fn: Function = api.get("run").map_err(|e| e.to_string())?;

        let source = format!("(async (tools, console) => {{ {code} \n}})");
        let script: Function = match ctx.eval(source.into_bytes()) {
            Ok(f) => f,
            Err(e) => return Err(format!("Invalid script: {}", exception_message(&ctx, &e))),
        };

        let _promise: rquickjs::Promise = match run_fn.call((script,)) {
            Ok(p) => p,
            Err(e) => return Err(exception_message(&ctx, &e)),
        };

        let mut started_at: std::collections::HashMap<u64, Instant> = std::collections::HashMap::new();
        let mut pending_calls = 0usize;
        let mut idle = 0u32;

        loop {
            if let Ok(slot) = terminal.lock() {
                if slot.is_some() {
                    break;
                }
            }
            let _ = ctx.drain_jobs();

            let mut progressed = false;
            while let Ok(reply) = reply_rx.try_recv() {
                progressed = true;
                pending_calls = pending_calls.saturating_sub(1);
                if let Some(begin) = started_at.remove(&reply.id) {
                    if let Some(rec) = records.get_mut(&reply.id) {
                        rec.status = if reply.ok { "ok" } else { "error" };
                        rec.duration = begin.elapsed();
                    }
                }
                if settle
                    .call::<_, ()>((reply.id as f64, reply.ok, reply.payload, reply.error))
                    .is_err()
                {
                    break;
                }
                let _ = ctx.drain_jobs();
            }

            if !progressed {
                match call_rx.recv_timeout(POLL) {
                    Ok(call) => {
                        progressed = true;
                        if order.len() >= MAX_CALLS {
                            let _ = settle.call::<_, ()>((
                                call.id as f64,
                                false,
                                String::new(),
                                format!("Too many tool calls in one script (limit {MAX_CALLS})"),
                            ));
                            let _ = ctx.drain_jobs();
                            continue;
                        }
                        order.push(call.id);
                        records.insert(
                            call.id,
                            CallRecord {
                                name: call.name.clone(),
                                status: "running",
                                duration: Duration::ZERO,
                            },
                        );
                        started_at.insert(call.id, Instant::now());
                        pending_calls += 1;
                        let reply_tx = reply_tx.clone();
                        let id = call.id;
                        match table.get(&call.name).cloned() {
                            Some(handler) => {
                                let args = call.args.clone();
                                std::thread::spawn(move || {
                                    let reply = match handler(&args) {
                                        Ok(text) => HostReply {
                                            id,
                                            ok: true,
                                            payload: serde_json::to_string(&json!(text))
                                                .unwrap_or_else(|_| "\"\"".into()),
                                            error: String::new(),
                                        },
                                        Err(e) => HostReply {
                                            id,
                                            ok: false,
                                            payload: String::new(),
                                            error: e,
                                        },
                                    };
                                    let _ = reply_tx.send(reply);
                                });
                            }
                            None => {
                                let _ = reply_tx.send(HostReply {
                                    id,
                                    ok: false,
                                    payload: String::new(),
                                    error: format!("Unknown tool '{}'", call.name),
                                });
                            }
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }

            if stop.stopped() {
                stopped = true;
                break;
            }
            if Instant::now() > deadline {
                timed_out = true;
                break;
            }
            if !progressed && pending_calls == 0 {
                idle += 1;
                if idle > 20 {
                    stalled = true;
                    break;
                }
            } else {
                idle = 0;
            }
        }

        Ok(())
    });

    if let Err(e) = driver {
        outcome.error = Some(e);
    } else if let Ok(slot) = terminal.lock() {
        match slot.as_ref() {
            Some((ok, body)) => {
                outcome.ok = *ok;
                if *ok {
                    outcome.value = body.get("value").cloned().unwrap_or(Json::Null);
                } else {
                    outcome.error = Some(
                        body.get("error")
                            .and_then(Json::as_str)
                            .unwrap_or("The script failed")
                            .to_string(),
                    );
                }
            }
            None => {
                outcome.error = Some(if stopped {
                    "Stopped.".to_string()
                } else if timed_out {
                    format!("Script timed out after {:.1} seconds", timeout.as_secs_f64())
                } else if stalled {
                    "The script is stalled — it awaits something that will never settle (there are no timers)".to_string()
                } else {
                    "The script ended without reporting a result".to_string()
                });
            }
        }
    }

    if let Ok(mut v) = finished.lock() {
        *v = true;
    }
    outcome.calls = order
        .into_iter()
        .filter_map(|id| records.remove(&id))
        .collect();
    for rec in outcome.calls.iter_mut() {
        if rec.status == "running" {
            rec.status = "cancelled";
        }
    }
    if let Ok(mut t) = texts.lock() {
        outcome.texts = std::mem::take(&mut *t);
    }
    if let Ok(mut c) = console.lock() {
        outcome.console = std::mem::take(&mut *c);
    }
    outcome.wall = started.elapsed();
    if !outcome.ok {
        if let Some(err) = outcome.error.clone() {
            if err.contains("interrupted") {
                outcome.error = Some(format!(
                    "Script timed out after {:.1} seconds — it never yielded to a tool call",
                    outcome.wall.as_secs_f64()
                ));
            } else if err.contains("out of memory") {
                outcome.error = Some(format!(
                    "Script exceeded the sandbox memory limit ({} MB)",
                    MEMORY_LIMIT_BYTES / (1024 * 1024)
                ));
            }
        }
    }
    outcome
}


pub fn available(
    agent: &Agent,
    allow_text: &str,
    aliases: Option<&std::collections::HashMap<String, String>>,
) -> BTreeMap<String, (String, String)> {
    let reverse: std::collections::HashMap<String, String> = aliases
        .map(|m| m.iter().map(|(real, alias)| (alias.clone(), real.clone())).collect())
        .unwrap_or_default();
    let mut out = BTreeMap::new();
    for (name, tool) in &agent.tools {
        let real = reverse.get(name).map(String::as_str).unwrap_or(name.as_str());
        if real == TOOL_NAME || tool.ends_turn {
            continue;
        }
        if !allowlist::matches_tool(allow_text, real) {
            continue;
        }
        let blurb = tool
            .spec
            .description
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim()
            .to_string();
        out.insert(name.clone(), (name.clone(), blurb));
    }
    out
}

fn describe(spec: &[(String, String)]) -> String {
    let mut s = String::from(
        "Run a JavaScript script that calls this session's tools.\n\n\
         `code` is the body of an async function: top-level `await` and `return` work; there are \
         no imports, no Node builtins, no timers and no network. Only the script's output reaches \
         you, so run independent calls in parallel and filter large results before showing them.\n\n\
         Call a tool with `tools.<name>(args)` — the call resolves to the tool's result text, and a \
         failed call rejects the await. `text(value)` and `console.log(value)` emit output (console \
         lines are grouped at the end); `return value` is reported as the script result; `exit()` \
         ends the script early. Every tool call is gated exactly as if you had called the tool \
         yourself (allowlist, approval, cancellation).\n\n\
         Tools:\n",
    );
    for (name, blurb) in spec {
        s.push_str(&format!("- {name}: {blurb}\n"));
    }
    s
}

pub fn register(
    agent: &mut Agent,
    enabled: Option<&Vec<String>>,
    allow_text: &str,
    session: &str,
    approvals: Arc<Approvals>,
    stop: Arc<Cancel>,
    aliases: Option<&std::collections::HashMap<String, String>>,
) {
    let display = crate::agent_loader::resolve_display(agent, aliases, TOOL_NAME);
    if let Some(list) = enabled {
        if !list.iter().any(|e| e == TOOL_NAME || e == &display) {
            return;
        }
    }
    let available = available(agent, allow_text, aliases);
    if available.is_empty() {
        return;
    }
    let mut table: BTreeMap<String, ToolHandler> = BTreeMap::new();
    for name in available.keys() {
        if let Some(tool) = agent.tools.get(name) {
            table.insert(name.clone(), Arc::clone(&tool.handler));
        }
    }
    let table = Arc::new(table);
    let spec: Vec<(String, String)> = available.values().cloned().collect();
    let description = describe(&spec);

    let allow_text = allow_text.to_string();
    let session = session.to_string();
    let gate = TOOL_NAME.to_string();
    let display_name = display.clone();

    let schema = json!({
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "JavaScript source — the body of an async function. Top-level await and return are allowed."
            },
            "timeout_ms": {
                "type": "number",
                "description": "Wall-clock limit for the script in milliseconds (default 60000, max 110000)."
            }
        },
        "required": ["code"]
    });
    let (properties, required) = crate::mcp::schema_parts(&schema);

    let _ = agent.tool(&display, &description, properties, required, move |args: &Json| {
        if stop.stopped() {
            return Ok("stopped".into());
        }
        if !allowlist::is_allowed(&allow_text, &gate, "")
            && !approvals.pinned(&session, &gate, "")
        {
            let decision = approvals.ask_cancellable(&session, &gate, "", args, &stop);
            if !decision.allowed() {
                return Ok(format!(
                    "denied: `{display_name}` was not approved by the user. Do not try it again."
                ));
            }
        }
        let code = args.get("code").and_then(Json::as_str).unwrap_or("");
        if code.trim().is_empty() {
            return Ok("error: `code` is required and must be a non-empty string".into());
        }
        if code.len() > MAX_SOURCE_BYTES {
            return Ok(format!(
                "error: `code` must be at most {} KB",
                MAX_SOURCE_BYTES / 1024
            ));
        }
        let outcome = run(
            code,
            &spec,
            Arc::clone(&table),
            timeout_of(args),
            Arc::clone(&stop),
        );
        Ok(render(&outcome))
    });
}

fn timeout_of(args: &Json) -> Duration {
    args.get("timeout_ms")
        .and_then(Json::as_u64)
        .filter(|v| *v > 0)
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_TIMEOUT)
        .min(MAX_TIMEOUT)
}

pub fn render(outcome: &Outcome) -> String {
    let mut parts = Vec::new();
    let wall = outcome.wall.as_secs_f64();
    let has_body = !outcome.texts.is_empty() || !outcome.console.is_empty();
    parts.push(match (outcome.ok, has_body) {
        (true, true) => format!("Script completed\nWall time {wall:.1} seconds\nOutput:"),
        (true, false) => format!("Script completed\nWall time {wall:.1} seconds"),
        (false, _) => "Script failed".to_string(),
    });
    if !outcome.texts.is_empty() {
        if outcome.texts.len() == 1 {
            parts.push(outcome.texts[0].clone());
        } else {
            for (i, text) in outcome.texts.iter().enumerate() {
                parts.push(format!(
                    "==> text {}/{} <==\n{text}",
                    i + 1,
                    outcome.texts.len()
                ));
            }
        }
    }
    if !outcome.console.is_empty() {
        let start = outcome.console.len().saturating_sub(CONSOLE_TAIL_LINES);
        let mut block = String::from("<console_output>");
        for line in &outcome.console[start..] {
            block.push('\n');
            block.push_str(line);
        }
        block.push_str("\n</console_output>");
        parts.push(block);
    }
    if !outcome.ok {
        parts.push(format!(
            "Error:\n{}",
            outcome.error.clone().unwrap_or_else(|| "unknown error".into())
        ));
        if !outcome.calls.is_empty() {
            let list = outcome
                .calls
                .iter()
                .map(|c| format!("{} ({})", c.name, c.status))
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!(
                "Tool calls made before the failure (they are not undone): {list}"
            ));
        }
    } else if !outcome.value.is_null() {
        let text = match &outcome.value {
            Json::String(s) => s.clone(),
            other => serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string()),
        };
        parts.push(format!("<return>\n{text}\n</return>"));
    }
    let text = parts.join("\n\n");
    if text.chars().count() > MAX_RENDER_CHARS {
        let head: String = text.chars().take(MAX_RENDER_CHARS).collect();
        return format!(
            "{head}\n\n… output truncated ({} characters total)",
            text.chars().count()
        );
    }
    text
}
