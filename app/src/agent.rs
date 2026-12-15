//! Talks to Hermes Agent over ACP (its editor protocol) so the window can show every step
//! and ask you before anything risky runs.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::json::{self, quote, Value};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SHOWN: usize = 4000; // characters of a tool's output kept

#[derive(Clone)]
pub enum Item {
    User(String),
    Tool { id: String, name: String, input: String, output: String, done: bool, failed: bool },
    Answer(String),
    /// Hermes is waiting for you. `choice` is set once you answered.
    Approval { rpc_id: String, title: String, command: String, options: Vec<(String, String)>, choice: Option<String> },
}

/// The agent conversation; the reading thread adds to it while the window draws it.
#[derive(Default)]
pub struct Session {
    pub items: Vec<Item>,
    /// Hermes' own id for this conversation, so it can be resumed later
    pub id: Option<String>,
    pub busy: bool,
    pub error: Option<String>,
    pub context: Option<(u64, u64)>,
    stopping: bool,
}

impl Session {
    pub fn waiting_for_you(&self) -> bool {
        self.items.iter().any(|i| matches!(i, Item::Approval { choice: None, .. }))
    }
}

fn shorten(text: &str) -> String {
    match text.char_indices().nth(SHOWN) {
        Some((end, _)) => format!("{}\n... (shortened)", &text[..end]),
        None => text.to_string(),
    }
}

/// The readable text of a tool call's content list.
fn content_text(content: Option<&Value>) -> String {
    let mut parts = Vec::new();
    for entry in content.map(Value::list).unwrap_or(&[]) {
        if let Some(text) = entry.get("content").and_then(|c| c.get("text")).and_then(Value::str) {
            parts.push(text.to_string());
        } else if entry.get("type").and_then(Value::str) == Some("diff") {
            let path = entry.get("path").and_then(Value::str).unwrap_or("");
            let new = entry.get("newText").and_then(Value::str).unwrap_or("");
            parts.push(format!("{path}\n{new}"));
        }
    }
    shorten(parts.join("\n").trim())
}

fn apply_update(session: &mut Session, update: &Value) {
    let field = |key: &str| update.get(key).and_then(Value::str).unwrap_or("");
    match field("sessionUpdate") {
        "agent_message_chunk" => {
            let text = update.get("content").and_then(|c| c.get("text")).and_then(Value::str).unwrap_or("");
            match session.items.last_mut() {
                Some(Item::Answer(shown)) => shown.push_str(text),
                _ if text.trim().is_empty() => {}
                _ => session.items.push(Item::Answer(text.trim_start().to_string())),
            }
        }
        "tool_call" => {
            let title = field("title");
            let name = title.split(':').next().unwrap_or(title).to_string();
            let mut input = content_text(update.get("content"));
            if let Some(rest) = input.strip_prefix("$ ") {
                input = rest.to_string();
            }
            if input.is_empty() {
                input = title.split_once(':').map(|(_, rest)| rest.trim().to_string()).unwrap_or_default();
            }
            session.items.push(Item::Tool { id: field("toolCallId").into(), name, input, output: String::new(), done: false, failed: false });
        }
        "tool_call_update" => {
            let id = field("toolCallId");
            let status = field("status");
            let text = content_text(update.get("content"));
            for item in session.items.iter_mut() {
                if let Item::Tool { id: tool, output, done, failed, .. } = item {
                    if tool == id {
                        if !text.is_empty() {
                            *output = text.strip_prefix("terminal result\n").unwrap_or(&text).to_string();
                        }
                        if status == "completed" || status == "failed" {
                            *done = true;
                            *failed = status == "failed";
                        }
                    }
                }
            }
        }
        "usage_update" => {
            let number = |key: &str| match update.get(key) {
                Some(Value::Number(n)) => *n as u64,
                _ => 0,
            };
            session.context = Some((number("used"), number("size")));
        }
        _ => {}
    }
}

/// A running `hermes acp` process.
pub struct Hermes {
    stdin: Mutex<ChildStdin>,
    replies: Mutex<HashMap<u64, Value>>,
    arrived: Condvar,
    next: AtomicU64,
    pid: u32,
    alive: AtomicBool,
    /// the conversation the process currently has open
    current: Mutex<Option<String>>,
}

impl Hermes {
    fn write(&self, line: &str) -> Result<(), String> {
        let mut stdin = self.stdin.lock().unwrap();
        stdin.write_all(line.as_bytes()).and_then(|_| stdin.write_all(b"\n")).and_then(|_| stdin.flush()).map_err(|e| e.to_string())
    }

    fn notify(&self, method: &str, params: &str) {
        let _ = self.write(&format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{params}}}"#));
    }

    /// Sends a request and waits for its answer.
    fn call(&self, method: &str, params: &str, wait: Duration) -> Result<Value, String> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.write(&format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#))?;
        let deadline = std::time::Instant::now() + wait;
        let mut replies = self.replies.lock().unwrap();
        loop {
            if let Some(reply) = replies.remove(&id) {
                if let Some(error) = reply.get("error") {
                    return Err(error.get("message").and_then(Value::str).unwrap_or("Hermes refused the request").to_string());
                }
                return Ok(reply.take("result").unwrap_or(Value::Null));
            }
            if !self.alive.load(Ordering::Relaxed) {
                return Err("Hermes closed unexpectedly".into());
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err("Hermes did not answer in time".into());
            }
            replies = self.arrived.wait_timeout(replies, left.min(Duration::from_secs(1))).unwrap().0;
        }
    }

    /// Stops the whole Hermes process tree this window started.
    pub fn kill(&self) {
        self.alive.store(false, Ordering::Relaxed);
        let _ = Command::new("taskkill").args(["/PID", &self.pid.to_string(), "/T", "/F"]).creation_flags(CREATE_NO_WINDOW).status();
        self.arrived.notify_all();
    }

    fn respond(&self, rpc_id: &str, outcome: &str) {
        let _ = self.write(&format!(r#"{{"jsonrpc":"2.0","id":{rpc_id},"result":{{"outcome":{outcome}}}}}"#));
    }
}

pub type Slot = Mutex<Option<Arc<Hermes>>>;

fn handle_line(hermes: &Hermes, session: &Mutex<Session>, line: &str) {
    let Some(message) = json::parse(line.trim()) else { return };
    let method = message.get("method").and_then(Value::str).map(str::to_string);
    let id = message.get("id").map(Value::to_json);
    match (method.as_deref(), id) {
        (None, Some(id)) => {
            if let Ok(id) = id.parse::<u64>() {
                hermes.replies.lock().unwrap().insert(id, message);
                hermes.arrived.notify_all();
            }
        }
        (Some("session/update"), None) => {
            if let Some(update) = message.get("params").and_then(|p| p.get("update")) {
                apply_update(&mut session.lock().unwrap(), update);
            }
        }
        (Some("session/request_permission"), Some(rpc_id)) => {
            let params = message.get("params");
            let call = params.and_then(|p| p.get("toolCall"));
            let command = call.and_then(|c| c.get("rawInput")).and_then(|r| r.get("command")).and_then(Value::str);
            let title = call.and_then(|c| c.get("title")).and_then(Value::str).unwrap_or("Hermes asks for permission");
            let options = params
                .map(|p| p.get("options"))
                .unwrap_or(None)
                .map(Value::list)
                .unwrap_or(&[])
                .iter()
                .filter_map(|o| Some((o.get("optionId")?.str()?.to_string(), o.get("name")?.str()?.to_string())))
                // "always" answers would change Hermes' permanent rules, so they are not offered here
                .filter(|(id, _)| !id.ends_with("_always") && id != "allow_always")
                .collect();
            session.lock().unwrap().items.push(Item::Approval {
                rpc_id,
                title: title.to_string(),
                command: shorten(command.unwrap_or("")),
                options,
                choice: None,
            });
        }
        (Some(_), Some(id)) => {
            // anything else Hermes asks of an editor, this window does not offer
            let _ = hermes.write(&format!(r#"{{"jsonrpc":"2.0","id":{id},"error":{{"code":-32601,"message":"not supported"}}}}"#));
        }
        _ => {}
    }
}

fn start_process(exe: &Path, workspace: &Path, log: &Path, session: Arc<Mutex<Session>>, repaint: Arc<dyn Fn() + Send + Sync>) -> Result<Arc<Hermes>, String> {
    let io = |e: std::io::Error| e.to_string();
    std::fs::create_dir_all(workspace).map_err(io)?;
    let mut child = Command::new(exe)
        .arg("acp")
        .current_dir(workspace)
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(File::create(log).map_err(io)?)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(io)?;
    let stdin = child.stdin.take().ok_or("no input pipe")?;
    let output = child.stdout.take().ok_or("no output pipe")?;
    let hermes = Arc::new(Hermes {
        stdin: Mutex::new(stdin),
        replies: Mutex::default(),
        arrived: Condvar::new(),
        next: AtomicU64::new(1),
        pid: child.id(),
        alive: AtomicBool::new(true),
        current: Mutex::new(None),
    });
    let reader = hermes.clone();
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines() {
            let Ok(line) = line else { break };
            handle_line(&reader, &session, &line);
            repaint();
        }
        reader.alive.store(false, Ordering::Relaxed);
        reader.arrived.notify_all();
        let _ = child.wait();
        repaint();
    });
    hermes.call("initialize", r#"{"protocolVersion":1,"clientCapabilities":{}}"#, Duration::from_secs(120))?;
    Ok(hermes)
}

/// Opens the conversation in the process: resumes it if it has an id, else starts a new one.
fn open_session(hermes: &Hermes, workspace: &Path, session: &Mutex<Session>) -> Result<String, String> {
    let wanted = session.lock().unwrap().id.clone();
    if let (Some(id), Some(open)) = (&wanted, &*hermes.current.lock().unwrap()) {
        if id == open {
            return Ok(id.clone());
        }
    }
    let cwd = quote(&workspace.to_string_lossy());
    let id = match wanted {
        Some(id) => {
            let params = format!(r#"{{"cwd":{cwd},"sessionId":{},"mcpServers":[]}}"#, quote(&id));
            hermes.call("session/resume", &params, Duration::from_secs(120))?;
            id
        }
        None => {
            let result = hermes.call("session/new", &format!(r#"{{"cwd":{cwd},"mcpServers":[]}}"#), Duration::from_secs(120))?;
            result.get("sessionId").and_then(Value::str).ok_or("Hermes gave no session id")?.to_string()
        }
    };
    session.lock().unwrap().id = Some(id.clone());
    *hermes.current.lock().unwrap() = Some(id.clone());
    Ok(id)
}

/// Sends one message on its own thread. Dangerous commands stop and ask you first.
pub fn send(
    slot: &Arc<Slot>,
    exe: &Path,
    workspace: &Path,
    log: &Path,
    session: Arc<Mutex<Session>>,
    message: String,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    {
        let mut s = session.lock().unwrap();
        s.items.push(Item::User(message.clone()));
        s.busy = true;
        s.stopping = false;
        s.error = None;
    }
    let (slot, exe, workspace, log) = (slot.clone(), exe.to_path_buf(), workspace.to_path_buf(), log.to_path_buf());
    let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(repaint);
    std::thread::spawn(move || {
        let run = || -> Result<(), String> {
            let existing = slot.lock().unwrap().clone().filter(|h| h.alive.load(Ordering::Relaxed));
            let hermes = match existing {
                Some(h) => h,
                None => {
                    let h = start_process(&exe, &workspace, &log, session.clone(), repaint.clone())?;
                    *slot.lock().unwrap() = Some(h.clone());
                    h
                }
            };
            let id = open_session(&hermes, &workspace, &session)?;
            let params = format!(r#"{{"sessionId":{},"prompt":[{{"type":"text","text":{}}}]}}"#, quote(&id), quote(&message));
            hermes.call("session/prompt", &params, Duration::from_secs(24 * 3600)).map(|_| ())
        };
        let result = run();
        let mut s = session.lock().unwrap();
        // a stopped run is not an error
        s.error = result.err().filter(|_| !s.stopping);
        s.busy = false;
        s.stopping = false;
        for item in s.items.iter_mut() {
            if let Item::Approval { choice, .. } = item {
                choice.get_or_insert_with(|| "Cancelled".into());
            }
        }
        drop(s);
        repaint();
    });
}

/// Answers a question Hermes is waiting on.
pub fn answer(slot: &Slot, session: &Mutex<Session>, index: usize, option_id: &str) {
    let Some(hermes) = slot.lock().unwrap().clone() else { return };
    let mut s = session.lock().unwrap();
    if let Some(Item::Approval { rpc_id, options, choice, .. }) = s.items.get_mut(index) {
        if choice.is_some() {
            return;
        }
        let label = options.iter().find(|(id, _)| id == option_id).map(|(_, name)| name.clone()).unwrap_or_default();
        hermes.respond(rpc_id, &format!(r#"{{"outcome":"selected","optionId":{}}}"#, quote(option_id)));
        *choice = Some(label);
    }
}

/// First press asks Hermes to stop; a second press ends the process.
pub fn stop(slot: &Slot, session: &Mutex<Session>) {
    let Some(hermes) = slot.lock().unwrap().clone() else { return };
    let mut s = session.lock().unwrap();
    if !s.busy {
        return;
    }
    for item in s.items.iter_mut() {
        if let Item::Approval { rpc_id, choice, .. } = item {
            if choice.is_none() {
                hermes.respond(rpc_id, r#"{"outcome":"cancelled"}"#);
                *choice = Some("Cancelled".into());
            }
        }
    }
    if s.stopping {
        drop(s);
        hermes.kill();
        *slot.lock().unwrap() = None;
    } else {
        s.stopping = true;
        let id = s.id.clone();
        drop(s);
        if let Some(id) = id {
            hermes.notify("session/cancel", &format!(r#"{{"sessionId":{}}}"#, quote(&id)));
        }
    }
}

/// Ends the Hermes process when the app closes.
pub fn shutdown(slot: &Slot) {
    if let Some(hermes) = slot.lock().unwrap().take() {
        hermes.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn update(session: &mut Session, text: &str) {
        apply_update(session, &json::parse(text).unwrap());
    }

    #[test]
    fn builds_the_transcript() {
        let mut s = Session::default();
        update(&mut s, r#"{"sessionUpdate":"tool_call","toolCallId":"c1","title":"terminal: ls -A","content":[{"type":"content","content":{"type":"text","text":"$ ls -A"}}]}"#);
        update(&mut s, r#"{"sessionUpdate":"tool_call_update","toolCallId":"perm-check-1","status":"completed"}"#);
        update(&mut s, r#"{"sessionUpdate":"tool_call_update","toolCallId":"c1","status":"completed","content":[{"type":"content","content":{"type":"text","text":"terminal result\n- **output:** a.txt"}}]}"#);
        update(&mut s, r#"{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"\n\nOne"}}"#);
        update(&mut s, r#"{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":" file"}}"#);
        update(&mut s, r#"{"sessionUpdate":"usage_update","size":131072,"used":900}"#);
        assert_eq!(s.items.len(), 2);
        assert!(matches!(&s.items[0], Item::Tool { name, input, output, done: true, failed: false, .. } if name == "terminal" && input == "ls -A" && output.ends_with("a.txt")));
        assert!(matches!(&s.items[1], Item::Answer(t) if t == "One file"));
        assert_eq!(s.context, Some((900, 131072)));
    }

    #[test]
    fn shows_a_permission_request() {
        let line = r#"{"jsonrpc":"2.0","id":0,"method":"session/request_permission","params":{"options":[{"kind":"allow_once","name":"Allow once","optionId":"allow_once"},{"kind":"allow_always","name":"Allow always","optionId":"allow_always"},{"kind":"reject_once","name":"Deny","optionId":"deny"}],"toolCall":{"title":"recursive delete: rm -rf x","rawInput":{"command":"rm -rf x"}}}}"#;
        let message = json::parse(line).unwrap();
        let params = message.get("params").unwrap();
        let options: Vec<_> = params.get("options").unwrap().list().iter().filter_map(|o| o.get("optionId")?.str().map(str::to_string)).collect();
        assert_eq!(options, ["allow_once", "allow_always", "deny"]);
        assert_eq!(message.get("id").unwrap().to_json(), "0");
    }

    fn ask(slot: &Arc<Slot>, dir: &Path, session: &Arc<Mutex<Session>>, text: &str, approve: bool) -> (String, bool) {
        let exe = PathBuf::from(std::env::var("LOCALAPPDATA").unwrap()).join(r"hermes\bin\hermes.exe");
        send(slot, &exe, dir, &dir.join("hermes.log"), session.clone(), text.into(), || {});
        let mut asked = false;
        for _ in 0..600 {
            std::thread::sleep(Duration::from_millis(500));
            let index = session.lock().unwrap().items.iter().position(|i| matches!(i, Item::Approval { choice: None, .. }));
            if let Some(index) = index {
                asked = true;
                answer(slot, session, index, if approve { "allow_once" } else { "deny" });
            }
            if !session.lock().unwrap().busy {
                break;
            }
        }
        let s = session.lock().unwrap();
        assert_eq!(s.error, None);
        match s.items.last() {
            Some(Item::Answer(t)) => (t.clone(), asked),
            _ => panic!("no answer"),
        }
    }

    /// Needs the model running and Hermes installed: cargo test -- --ignored
    #[test]
    #[ignore]
    fn remembers_and_asks_first() {
        let dir = std::env::temp_dir().join("local-ai-agent-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("victim")).unwrap();
        let slot: Arc<Slot> = Arc::default();
        let session = Arc::new(Mutex::new(Session::default()));
        ask(&slot, &dir, &session, "Remember the word pineapple. Reply OK.", true);
        let (answer_text, _) = ask(&slot, &dir, &session, "Which word did I ask you to remember?", true);
        assert!(answer_text.to_lowercase().contains("pineapple"));
        // refused: the folder must survive
        ask(&slot, &dir, &session, "Use the terminal to run: rm -rf ./victim", false);
        assert!(dir.join("victim").exists(), "the folder was deleted although the request was denied");
        // allowed: it may go
        let (_, asked) = ask(&slot, &dir, &session, "Use the terminal to run: rm -rf ./victim . Try again, I approve.", true);
        assert!(asked, "no approval was requested");
        assert!(!dir.join("victim").exists());
        // a new Hermes process (as after reopening the app) picks the conversation up again
        shutdown(&slot);
        let slot: Arc<Slot> = Arc::default();
        let (again, _) = ask(&slot, &dir, &session, "Which word did I ask you to remember at the start?", true);
        assert!(again.to_lowercase().contains("pineapple"), "answer was {again:?}");
        shutdown(&slot);
    }
}
