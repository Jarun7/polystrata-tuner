//! A small streaming client for the local model's chat API (standard library only).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone)]
pub struct Turn {
    pub user: bool,
    pub text: String,
}

/// One answer as it arrives.
#[derive(Default)]
pub struct Reply {
    pub text: String,
    pub thinking: bool,
    pub done: bool,
    pub error: Option<String>,
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn request_body(history: &[Turn], effort: &str) -> String {
    let messages: Vec<String> = history
        .iter()
        .map(|t| format!(r#"{{"role":"{}","content":"{}"}}"#, if t.user { "user" } else { "assistant" }, escape(&t.text)))
        .collect();
    format!(r#"{{"messages":[{}],"stream":true,"reasoning_effort":"{effort}","max_tokens":8000}}"#, messages.join(","))
}

fn hex4(chars: &mut std::str::Chars) -> Option<u32> {
    let digits: String = chars.by_ref().take(4).collect();
    u32::from_str_radix(&digits, 16).ok()
}

/// The string value of `"key":"..."` in a line of JSON, unescaped.
pub fn string_field(json: &str, key: &str) -> Option<String> {
    let marker = format!("\"{key}\":");
    let rest = json[json.find(&marker)? + marker.len()..].trim_start().strip_prefix('"')?;
    let mut chars = rest.chars();
    let mut out = String::new();
    loop {
        match chars.next()? {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => {}
                'b' | 'f' => {}
                'u' => {
                    let mut code = hex4(&mut chars)?;
                    if (0xD800..0xDC00).contains(&code) {
                        // a surrogate pair: the second half follows as another \u escape
                        chars.next();
                        chars.next();
                        let low = hex4(&mut chars)?;
                        code = 0x10000 + ((code - 0xD800) << 10) + (low.wrapping_sub(0xDC00) & 0x3FF);
                    }
                    out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                }
                c => out.push(c),
            },
            c => out.push(c),
        }
    }
}

/// Undoes HTTP chunked encoding while reading.
struct Chunked<R: BufRead> {
    inner: R,
    left: usize,
    end: bool,
}

impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.left == 0 {
            if self.end {
                return Ok(0);
            }
            let mut line = String::new();
            if self.inner.read_line(&mut line)? == 0 {
                return Ok(0);
            }
            if line.trim().is_empty() {
                continue;
            }
            self.left = usize::from_str_radix(line.trim().split(';').next().unwrap_or(""), 16)
                .map_err(|_| std::io::Error::other("bad chunk size"))?;
            self.end = self.left == 0;
        }
        let want = self.left.min(buf.len());
        let n = self.inner.read(&mut buf[..want])?;
        self.left -= n;
        Ok(n)
    }
}

fn stream(port: u16, body: &str, reply: &Mutex<Reply>, cancel: &AtomicBool, repaint: &dyn Fn()) -> Result<(), String> {
    let io = |e: std::io::Error| format!("connection problem: {e}");
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut socket = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(io)?;
    // a long prompt can take minutes before the first word, so allow for that
    socket.set_read_timeout(Some(Duration::from_secs(600))).map_err(io)?;
    write!(
        socket,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .map_err(io)?;

    let mut reader = BufReader::new(socket);
    let mut status = String::new();
    reader.read_line(&mut status).map_err(io)?;
    let mut chunked = false;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).map_err(io)? == 0 || header.trim().is_empty() {
            break;
        }
        let header = header.to_ascii_lowercase();
        chunked |= header.starts_with("transfer-encoding:") && header.contains("chunked");
    }
    let body: Box<dyn Read> = if chunked {
        Box::new(Chunked { inner: reader, left: 0, end: false })
    } else {
        Box::new(reader)
    };
    let mut body = BufReader::new(body);
    if !status.contains(" 200 ") {
        let mut text = String::new();
        let _ = body.read_to_string(&mut text);
        return Err(string_field(&text, "message").unwrap_or_else(|| status.trim().to_string()));
    }

    let mut line = String::new();
    loop {
        line.clear();
        // returning drops the connection, which tells the server to stop writing
        if cancel.load(Ordering::Relaxed) || body.read_line(&mut line).map_err(io)? == 0 {
            return Ok(());
        }
        let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
        if data == "[DONE]" {
            return Ok(());
        }
        if data.starts_with("{\"error\"") {
            return Err(string_field(data, "message").unwrap_or_else(|| data.to_string()));
        }
        let mut reply = reply.lock().unwrap();
        if let Some(piece) = string_field(data, "content") {
            reply.text.push_str(&piece);
            reply.thinking = false;
        } else if string_field(data, "reasoning_content").is_some_and(|t| !t.is_empty()) {
            reply.thinking = true;
        }
        drop(reply);
        repaint();
    }
}

/// Sends the conversation on its own thread; the returned value fills in as the answer arrives.
pub fn send(port: u16, history: &[Turn], effort: &str, cancel: Arc<AtomicBool>, repaint: impl Fn() + Send + 'static) -> Arc<Mutex<Reply>> {
    let body = request_body(history, effort);
    let reply = Arc::new(Mutex::new(Reply::default()));
    let out = reply.clone();
    std::thread::spawn(move || {
        let result = stream(port, &body, &out, &cancel, &repaint);
        let mut reply = out.lock().unwrap();
        reply.error = result.err();
        reply.done = true;
        drop(reply);
        repaint();
    });
    reply
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_escaped_strings() {
        let line = r#"{"delta":{"content":"a \"b\"\n₹ 😀"}}"#;
        assert_eq!(string_field(line, "content").unwrap(), "a \"b\"\n\u{20b9} \u{1F600}");
        assert_eq!(string_field(r#"{"reasoning_content":"x"}"#, "content"), None);
    }

    #[test]
    fn round_trips_what_it_sends() {
        let body = request_body(&[Turn { user: true, text: "say \"hi\"\\\n".into() }], "low");
        assert_eq!(string_field(&body, "content").unwrap(), "say \"hi\"\\\n");
    }

    #[test]
    fn joins_chunks() {
        let raw: &[u8] = b"4\r\ndata\r\n3\r\n: 1\r\n0\r\n\r\n";
        let mut out = String::new();
        Chunked { inner: BufReader::new(raw), left: 0, end: false }.read_to_string(&mut out).unwrap();
        assert_eq!(out, "data: 1");
    }

    /// Needs the model running: cargo test -- --ignored
    #[test]
    #[ignore]
    fn answers_from_the_running_model() {
        let history = [Turn { user: true, text: "What is 17 times 23? Reply with the number only.".into() }];
        let reply = send(8080, &history, "low", Arc::new(AtomicBool::new(false)), || {});
        while !reply.lock().unwrap().done {
            std::thread::sleep(Duration::from_millis(200));
        }
        let reply = reply.lock().unwrap();
        assert_eq!(reply.error, None);
        assert!(reply.text.contains("391"), "answer was {:?}", reply.text);
    }
}
