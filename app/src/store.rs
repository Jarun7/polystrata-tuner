//! Saved chats: one small JSON file per conversation.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::agent::Item;
use crate::json::{self, quote, Value};

pub struct Saved {
    pub id: String,
    pub title: String,
    pub agent: bool,
    pub updated: u64,
    /// Hermes' id for the conversation, to resume it
    pub hermes_session: Option<String>,
    pub items: Vec<Item>,
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn file(dir: &Path, id: &str) -> PathBuf {
    // ids are made of digits only; anything else is not ours
    let safe: String = id.chars().filter(char::is_ascii_digit).collect();
    dir.join(format!("{safe}.json"))
}

pub fn title_from(text: &str) -> String {
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("New chat").trim();
    let mut title: String = line.chars().take(40).collect();
    if line.chars().count() > 40 {
        title.push_str("...");
    }
    title
}

pub fn save(dir: &Path, chat: &Saved) -> Result<(), String> {
    let mut items = Vec::new();
    for item in &chat.items {
        match item {
            Item::User(text) => items.push(format!(r#"{{"t":"user","text":{}}}"#, quote(text))),
            Item::Answer(text) => items.push(format!(r#"{{"t":"answer","text":{}}}"#, quote(text))),
            Item::Tool { name, input, output, failed, .. } => items.push(format!(
                r#"{{"t":"tool","name":{},"input":{},"output":{},"failed":{failed}}}"#,
                quote(name),
                quote(input),
                quote(output)
            )),
            Item::Approval { .. } => {}
        }
    }
    let hermes = chat.hermes_session.as_deref().map(quote).unwrap_or_else(|| "null".into());
    let text = format!(
        r#"{{"id":{},"title":{},"agent":{},"updated":{},"hermes_session":{hermes},"items":[{}]}}"#,
        quote(&chat.id),
        quote(&chat.title),
        chat.agent,
        chat.updated,
        items.join(",")
    );
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    // write beside it, then rename, so a crash never leaves half a chat
    let path = file(dir, &chat.id);
    let temp = path.with_extension("tmp");
    fs::write(&temp, text).map_err(|e| e.to_string())?;
    fs::rename(&temp, &path).map_err(|e| e.to_string())
}

fn read(path: &Path) -> Option<Saved> {
    let value = json::parse(&fs::read_to_string(path).ok()?)?;
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::str).unwrap_or("").to_string();
    let items = value
        .get("items")?
        .list()
        .iter()
        .filter_map(|i| {
            Some(match i.get("t")?.str()? {
                "user" => Item::User(text(i, "text")),
                "answer" => Item::Answer(text(i, "text")),
                "tool" => Item::Tool {
                    id: String::new(),
                    name: text(i, "name"),
                    input: text(i, "input"),
                    output: text(i, "output"),
                    done: true,
                    failed: i.get("failed") == Some(&Value::Bool(true)),
                },
                _ => return None,
            })
        })
        .collect();
    Some(Saved {
        id: text(&value, "id"),
        title: text(&value, "title"),
        agent: value.get("agent") == Some(&Value::Bool(true)),
        updated: match value.get("updated") {
            Some(Value::Number(n)) => *n as u64,
            _ => 0,
        },
        hermes_session: value.get("hermes_session").and_then(Value::str).map(str::to_string),
        items,
    })
}

pub fn load(dir: &Path, id: &str) -> Option<Saved> {
    read(&file(dir, id))
}

/// All saved chats, newest first.
pub fn list(dir: &Path) -> Vec<Saved> {
    let mut chats: Vec<Saved> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter_map(|p| read(&p))
        .collect();
    chats.sort_by(|a, b| b.updated.cmp(&a.updated));
    chats
}

pub fn delete(dir: &Path, id: &str) {
    let _ = fs::remove_file(file(dir, id));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_and_loads_a_chat() {
        let dir = std::env::temp_dir().join(format!("local-ai-store-{}", now()));
        let chat = Saved {
            id: "123".into(),
            title: "Hi \"there\"".into(),
            agent: true,
            updated: 5,
            hermes_session: Some("local-abc".into()),
            items: vec![
                Item::User("line one\nline \u{20b9}".into()),
                Item::Tool { id: "x".into(), name: "terminal".into(), input: "ls".into(), output: "a\\b".into(), done: true, failed: true },
                Item::Answer("done \u{1F600}".into()),
            ],
        };
        save(&dir, &chat).unwrap();
        save(&dir, &Saved { id: "9".into(), updated: 9, items: vec![], title: "newer".into(), agent: false, hermes_session: None }).unwrap();
        let all = list(&dir);
        assert_eq!(all.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["9", "123"]);
        let back = load(&dir, "123").unwrap();
        assert_eq!(back.title, "Hi \"there\"");
        assert!(back.agent && back.hermes_session.as_deref() == Some("local-abc"));
        assert!(matches!(&back.items[0], Item::User(t) if t == "line one\nline \u{20b9}"));
        assert!(matches!(&back.items[1], Item::Tool { output, failed: true, .. } if output == "a\\b"));
        assert!(matches!(&back.items[2], Item::Answer(t) if t == "done \u{1F600}"));
        delete(&dir, "123");
        assert!(load(&dir, "123").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn makes_short_titles() {
        assert_eq!(title_from("\n  hello world  \nsecond"), "hello world");
        assert_eq!(title_from(&"x".repeat(60)).chars().count(), 43);
    }
}
