//! Gateway-mode integration tests (PLAN RUNTIME §3.1.6).
//!
//! Spins up `tests/gateway/fake_aigw.py` and drives real turns through the
//! harness: completions must carry the `x-aigw-*` metadata headers, deps
//! must start before the first completion and release after the keep-warm
//! grace, turn start/end must reach the gateway, and the drain-then-swap
//! ordering primitives must hold a swap-required item while another
//! session's queue head is servable.

use std::io::{BufRead, BufReader};
use std::process::{Child, Stdio};
use std::sync::Arc;
use std::time::Duration;

use angela::agent_loader::{AgentDef, ModelDep};
use angela::aigw::Aigw;
use angela::harness::{run_turn, TurnRequest};
use serde_json::{json, Value};

fn dep(reference: &str) -> ModelDep {
    ModelDep {
        reference: reference.to_string(),
        fallbacks: Vec::new(),
        optional: false,
    }
}

/// A running fake aigw; records every admin/completion event as JSONL.
struct Fake {
    child: Child,
    port: u16,
    dir: std::path::PathBuf,
}

impl Fake {
    fn start(tag: &str) -> Fake {
        let dir = std::env::temp_dir().join(format!(
            "angela-gw-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        ));
        std::fs::create_dir_all(&dir).expect("create fake dir");
        let record = dir.join("events.jsonl");
        let fake_py = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/gateway/fake_aigw.py");
        let mut child = std::process::Command::new("python3")
            .arg(fake_py)
            .arg("--port")
            .arg("0")
            .arg("--record")
            .arg(&record)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn fake aigw");
        let stdout = child.stdout.as_mut().expect("stdout");
        let mut line = String::new();
        BufReader::new(stdout).read_line(&mut line).expect("read PORT line");
        let port: u16 = line
            .trim()
            .strip_prefix("PORT=")
            .expect("PORT= line")
            .parse()
            .expect("port number");
        Fake { child, port, dir }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn events(&self) -> Vec<Value> {
        let path = self.dir.join("events.jsonl");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Vec::new();
        };
        text.lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .collect()
    }

    fn app_dir(&self, name: &str) -> std::path::PathBuf {
        let dir = self.dir.join(name);
        std::fs::create_dir_all(&dir).expect("create app dir");
        dir
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn app_state(dir: &std::path::Path, aigw: Arc<Aigw>) -> Arc<angela::serve::AppState> {
    let mut app = angela::serve::AppState::new(dir, 0).expect("AppState::new");
    // Override whatever env the test process happens to have — the test
    // always points at its own fake.
    app.aigw = Some(aigw);
    Arc::new(app)
}

/// One full turn through the harness: the completion reaches the gateway
/// with metadata headers, the dep starts before it, the turn is announced
/// and ended, and the dep releases after the keep-warm grace.
#[test]
fn turn_carries_metadata_and_manages_deps() {
    let fake = Fake::start("meta");
    let aigw = Aigw::new(fake.url(), None, "k".into());
    let _ = aigw.state(); // refresh keep_warm (=1s in the fake) from /state

    let dir = fake.app_dir("app");
    let app = app_state(&dir, aigw.clone());

    let def = AgentDef {
        name: "gwtest".into(),
        model: "local:fake1".into(),
        models: vec![dep("local:fake1")],
        ..Default::default()
    };

    let req = TurnRequest {
        tab_id: "t1".into(),
        content: "hello".into(),
        agent: None,
        model: None,
        new_session: true,
        session_id: None,
        from: None,
        reply_to: None,
    };
    let mut events: Vec<Value> = Vec::new();
    let mut emit = |v: &Value| {
        events.push(v.clone());
        true
    };
    let res = run_turn(
        &app,
        &app.store,
        &app.tabs,
        &app.rt,
        &app.project_root,
        &app.mcp,
        &app.cancels,
        &app.approvals,
        &def,
        req,
        &mut emit,
    );
    assert!(res.is_ok(), "run_turn failed: {res:?}");

    let done = events
        .iter()
        .rev()
        .find(|e| e.get("type").and_then(Value::as_str) == Some("done"))
        .expect("done event");
    assert_eq!(done.get("ok"), Some(&json!(true)), "done event: {done}");

    let assistant = events
        .iter()
        .find(|e| e.pointer("/card/kind").and_then(Value::as_str) == Some("assistant"))
        .expect("assistant card");
    let text = assistant
        .pointer("/card/text")
        .and_then(Value::as_str)
        .expect("assistant text")
        .to_string();
    assert!(
        text.contains("served-by:local:fake1"),
        "wire model not echoed: {text}"
    );
    for h in ["session", "turn", "agent", "model"] {
        let pat = format!("hdr:{h}=");
        let i = text
            .find(&pat)
            .unwrap_or_else(|| panic!("missing {pat} in completion: {text}"));
        let value = text[i + pat.len()..].split('|').next().unwrap_or("");
        assert!(!value.is_empty(), "empty hdr:{h}");
    }
    assert!(text.contains("hdr:agent=gwtest"), "{text}");
    assert!(text.contains("hdr:model=local:fake1"), "{text}");

    // Gateway records: the dep started before the completion, and the turn
    // was announced and ended.
    let evs = fake.events();
    let kind = |e: &Value| {
        e.get("kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let kinds: Vec<String> = evs.iter().map(kind).collect();
    let first = |k: &str| kinds.iter().position(|x| x == k);
    assert!(kinds.iter().any(|k| k == "start"), "{kinds:?}");
    assert!(first("start") < first("completion"), "{kinds:?}");
    assert!(kinds.iter().any(|k| k == "turn_start"), "{kinds:?}");
    assert!(kinds.iter().any(|k| k == "turn_end"), "{kinds:?}");
    let turn_start = evs
        .iter()
        .find(|e| e.get("kind").and_then(Value::as_str) == Some("turn_start"))
        .expect("turn_start record");
    let notified = turn_start
        .get("turn")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    assert!(!notified.is_empty());
    assert!(
        text.contains(&format!("hdr:turn={notified}")),
        "header turn id != notified turn id: {text} vs {notified:?}"
    );

    // Keep-warm release: refs dropped to 0 when the turn ended; after the
    // grace the reaper (driven here for determinism) stops the dep.
    std::thread::sleep(Duration::from_millis(1200));
    aigw.sweep();
    let evs = fake.events();
    assert!(
        evs.iter().any(|e| {
            e.get("kind").and_then(Value::as_str) == Some("stop")
                && e.get("alias").and_then(Value::as_str) == Some("fake1")
        }),
        "dep not stopped after keep-warm: {evs:?}"
    );
    assert!(!aigw.is_ready("fake1"));
}

/// Dep lifecycle against the fake's swap semantics: a same-port start is
/// gate-timed (pending_swap) while an active turn needs the blocker, and
/// completes once the turn ends — exercising the polling path in
/// `ensure_one`.
#[test]
fn dep_start_is_gate_timed_when_port_is_held() {
    let fake = Fake::start("swap");
    let aigw = Aigw::new(fake.url(), None, "k".into());

    // fake1 up (no contention).
    let (ok, errs) = aigw.ensure_all(&[dep("local:fake1")]);
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(ok, vec!["fake1".to_string()]);
    assert!(aigw.is_ready("fake1"));

    // An active turn needs fake1 → starting fake2 (same port) is pending.
    aigw
        .turn("s1", "t1", "start", &["local:fake1".to_string()])
        .unwrap();

    // End the turn from another thread after a beat; the fake executes the
    // swap when it sees the gate open, and ensure_one's poll observes it.
    let ender = {
        let aigw = aigw.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(900));
            aigw.turn("s1", "t1", "end", &[]).unwrap();
        })
    };
    let (ok2, errs2) = aigw.ensure_all(&[dep("local:fake2")]);
    ender.join().unwrap();
    assert!(errs2.is_empty(), "{errs2:?}");
    assert_eq!(ok2, vec!["fake2".to_string()]);
    assert!(aigw.is_ready("fake2"));
    // The blocker is gone per the gateway's own view (angela's local
    // tracking catches up via the reaper; the live phase is the truth).
    assert_eq!(aigw.phase("fake1").as_deref(), Some("stopped"));

    let evs = fake.events();
    assert!(
        evs.iter()
            .any(|e| e.get("kind").and_then(Value::as_str) == Some("pending_swap")),
        "expected a pending_swap record: {evs:?}"
    );
    assert!(
        evs.iter().any(|e| {
            e.get("kind").and_then(Value::as_str) == Some("swap")
                && e.get("target").and_then(Value::as_str) == Some("fake2")
        }),
        "swap not executed: {evs:?}"
    );
}

/// Drain-then-swap ordering: an item whose dep would displace a running
/// preset waits while another session's queue head is fully servable, and
/// proceeds once it is not.
#[test]
fn swap_hold_waits_for_servable_heads() {
    let fake = Fake::start("order");
    let aigw = Aigw::new(fake.url(), None, "k".into());
    let _ = aigw.state();

    // fake1 running (started by us); fake2 shares its port; fake3 is apart.
    let (ok, errs) = aigw.ensure_all(&[dep("local:fake1")]);
    assert!(errs.is_empty(), "{errs:?}");
    assert!(!ok.is_empty());
    assert!(aigw.would_displace(&["fake2".to_string()]));
    assert!(!aigw.would_displace(&["fake3".to_string()]));

    let dir = fake.app_dir("app");
    let app = app_state(&dir, aigw.clone());
    let store = &app.store;

    let b = AgentDef {
        name: "bagent".into(),
        models: vec![dep("local:fake1")], // ready
        ..Default::default()
    };
    store.agents().save(&b, None).expect("save bagent");
    let c = AgentDef {
        name: "cagent".into(),
        models: vec![dep("local:fake2")], // not running
        ..Default::default()
    };
    store.agents().save(&c, None).expect("save cagent");

    let head_b = store.queue_push("sb", "x", "", "bagent", "", "tab");
    let head_c = store.queue_push("sc", "x", "", "cagent", "", "tab");

    // An item needing fake2 (a swap) waits while bagent's head is servable.
    assert!(angela::harness::swap_hold(
        store, &aigw, "sa", &[dep("local:fake2")]
    ));
    // A fresh-start item (fake3, no collision) never waits.
    assert!(!angela::harness::swap_hold(
        store, &aigw, "sa", &[dep("local:fake3")]
    ));
    // With only the unservable head left, the swap item proceeds.
    store.queue_remove("sb", &head_b);
    assert!(!angela::harness::swap_hold(
        store, &aigw, "sa", &[dep("local:fake2")]
    ));
    // cagent's head is not servable on its own.
    assert!(!angela::harness::other_head_servable(store, &aigw, "sa"));
    store.queue_remove("sc", &head_c);
}