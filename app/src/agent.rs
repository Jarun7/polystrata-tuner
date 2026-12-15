//! Runs Hermes Agent one message at a time and turns its events into things the window can show.

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::json::{self, Value};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SHOWN: usize = 4000; // characters of a tool's output kept for the window

pub enum Item {
    User(String),
    Tool { name: String, input: String, output: String, done: bool, failed: bool },
    Answer(String),
}

/// The agent conversation; the reading thread adds to it while the window draws it.
#[derive(Default)]
pub struct Session {
    pub items: Vec<Item>,
    pub id: Option<String>,
    pub busy: bool,
    pub error: Option<String>,
    /// process id of the running Hermes, for stopping it
    pub pid: Option<u32>,
}

fn shorten(text: &str) -> String {
    match text.char_indices().nth(SHOWN) {
        Some((end, _)) => format!("{}\n... (shortened)", &text[..end]),
        None => text.to_string(),
    }
}

/// What the tool was asked to do, on one or a few lines.
fn describe(input: Option<&Value>) -> String {
    let Some(input) = input else { return String::new() };
    for key in ["command", "code", "path", "file_path", "query", "url"] {
        if let Some(text) = input.get(key).and_then(Value::str) {
            return shorten(text);
        }
    }
    shorten(&input.plain())
}

/// Tool output often arrives as JSON inside a string; show the useful part of it.
fn readable(output: &str) -> String {
    if let Some(inner) = json::parse(output) {
        for key in ["output", "content", "error"] {
            if let Some(text) = inner.get(key).and_then(Value::str).filter(|t| !t.is_empty()) {
                return shorten(text);
            }
        }
    }
    shorten(output)
}

/// Applies one line of `--format stream-json`.
pub fn apply(session: &mut Session, line: &str) {
    let Some(event) = json::parse(line.trim()) else { return };
    let field = |key: &str| event.get(key).and_then(Value::str).unwrap_or("");
    match field("type") {
        "text" => match session.items.last_mut() {
            Some(Item::Answer(text)) => text.push_str(field("text")),
            _ => session.items.push(Item::Answer(field("text").trim_start().to_string())),
        },
        "tool_use" => session.items.push(Item::Tool {
            name: field("name").to_string(),
            input: describe(event.get("input")),
            output: String::new(),
            done: false,
            failed: false,
        }),
        "tool_result" => {
            let waiting = session.items.iter_mut().find_map(|item| match item {
                Item::Tool { name, output, done, failed, .. } if !*done && name == field("name") => Some((output, done, failed)),
                _ => None,
            });
            if let Some((output, done, failed)) = waiting {
                *output = readable(field("output"));
                *done = true;
                *failed = event.get("is_error") == Some(&Value::Bool(true));
            }
        }
        "result" => {
            if !field("session_id").is_empty() {
                session.id = Some(field("session_id").to_string());
            }
            // the final text is complete, with the line breaks the streamed pieces can lack
            let text = field("text").trim().to_string();
            if !text.is_empty() {
                match session.items.last_mut() {
                    Some(Item::Answer(shown)) => *shown = text,
                    _ => session.items.push(Item::Answer(text)),
                }
            }
        }
        _ => {}
    }
}

/// Sends one message to Hermes on its own thread. Dangerous commands stay blocked: no --yolo.
pub fn send(
    exe: &Path,
    workspace: &Path,
    log: &Path,
    session: Arc<Mutex<Session>>,
    message: String,
    effort: &str,
    repaint: impl Fn() + Send + 'static,
) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    std::fs::create_dir_all(workspace).map_err(io)?;
    let mut command = Command::new(exe);
    command.args(["chat", "--query-file", "-", "--format", "stream-json", "--source", "tool", "--reasoning", effort]);
    if let Some(id) = &session.lock().unwrap().id {
        command.args(["--resume", id]);
    }
    let mut child = command
        .current_dir(workspace)
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(File::create(log).map_err(io)?)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(io)?;
    // the message goes through stdin, so nothing in it is ever read by a shell
    child.stdin.take().ok_or("no input pipe")?.write_all(message.as_bytes()).map_err(io)?;
    let output = child.stdout.take().ok_or("no output pipe")?;
    {
        let mut s = session.lock().unwrap();
        s.items.push(Item::User(message));
        s.busy = true;
        s.error = None;
        s.pid = Some(child.id());
    }
    let log = log.to_path_buf();
    std::thread::spawn(move || {
        for line in BufReader::new(output).lines() {
            let Ok(line) = line else { break };
            apply(&mut session.lock().unwrap(), &line);
            repaint();
        }
        let ok = child.wait().is_ok_and(|status| status.success());
        let mut s = session.lock().unwrap();
        // pid is cleared by Stop, so a stopped run is not reported as a failure
        if !ok && s.pid.is_some() {
            s.error = Some(format!("Hermes stopped with an error. Details are in {}", log.display()));
        }
        s.pid = None;
        s.busy = false;
        drop(s);
        repaint();
    });
    Ok(())
}

pub fn stop(session: &Mutex<Session>) {
    // only the process tree this window started
    if let Some(pid) = session.lock().unwrap().pid.take() {
        let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).creation_flags(CREATE_NO_WINDOW).status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn builds_the_transcript() {
        let mut s = Session::default();
        for line in [
            r#"{"type":"system","subtype":"init","session_id":""}"#,
            r#"{"type":"tool_use","name":"terminal","input":{"command":"ls -A"}}"#,
            r#"{"type":"tool_result","name":"terminal","output":"{\"output\": \"a.txt\", \"exit_code\": 0}","is_error":false}"#,
            r#"{"type":"text","text":"\n\nOne"}"#,
            r#"{"type":"text","text":" file"}"#,
            r#"{"type":"result","session_id":"abc","text":"One file.\nDone."}"#,
        ] {
            apply(&mut s, line);
        }
        assert_eq!(s.id.as_deref(), Some("abc"));
        assert_eq!(s.items.len(), 2);
        assert!(matches!(&s.items[0], Item::Tool { input, output, done: true, failed: false, .. } if input == "ls -A" && output == "a.txt"));
        assert!(matches!(&s.items[1], Item::Answer(t) if t == "One file.\nDone."));
    }

    /// Needs the model running and Hermes installed: cargo test -- --ignored
    #[test]
    #[ignore]
    fn remembers_the_conversation() {
        let exe = PathBuf::from(std::env::var("LOCALAPPDATA").unwrap()).join(r"hermes\bin\hermes.exe");
        let dir = std::env::temp_dir().join("local-ai-agent-test");
        let session = Arc::new(Mutex::new(Session::default()));
        let ask = |text: &str| {
            send(&exe, &dir, &dir.join("hermes.log"), session.clone(), text.into(), "low", || {}).unwrap();
            while session.lock().unwrap().busy {
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
            let s = session.lock().unwrap();
            assert_eq!(s.error, None);
            match s.items.last() {
                Some(Item::Answer(t)) => t.clone(),
                _ => panic!("no answer"),
            }
        };
        ask("Remember the word pineapple. Reply OK.");
        assert!(ask("Which word did I ask you to remember?").to_lowercase().contains("pineapple"));
    }
}
