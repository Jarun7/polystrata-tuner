//! Just enough JSON reading for Hermes' event lines.

#[derive(Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Map(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Takes one field out of an object.
    pub fn take(self, key: &str) -> Option<Value> {
        match self {
            Value::Map(pairs) => pairs.into_iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The value written back as JSON, for echoing an id.
    pub fn to_json(&self) -> String {
        match self {
            Value::Text(s) => quote(s),
            Value::Number(n) if n.fract() == 0.0 => format!("{}", *n as i64),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            _ => "null".into(),
        }
    }

    pub fn list(&self) -> &[Value] {
        match self {
            Value::List(items) => items,
            _ => &[],
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }

    /// A short readable form, for showing what a tool was asked to do.
    pub fn plain(&self) -> String {
        match self {
            Value::Null => "null".into(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            Value::Text(s) => s.clone(),
            Value::List(items) => items.iter().map(Value::plain).collect::<Vec<_>>().join(", "),
            Value::Map(pairs) => pairs.iter().map(|(k, v)| format!("{k}: {}", v.plain())).collect::<Vec<_>>().join("\n"),
        }
    }
}

/// A string as JSON, quotes included.
pub fn quote(text: &str) -> String {
    format!("\"{}\"", escape(text))
}

pub fn escape(text: &str) -> String {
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

pub fn parse(text: &str) -> Option<Value> {
    let mut p = Parser { chars: text.chars().peekable(), depth: 0 };
    let value = p.value()?;
    p.space();
    p.chars.next().is_none().then_some(value)
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    depth: u32,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.chars.peek().is_some_and(|c| c.is_whitespace()) {
            self.chars.next();
        }
    }

    fn eat(&mut self, want: char) -> bool {
        self.space();
        if self.chars.peek() == Some(&want) {
            self.chars.next();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Option<Value> {
        self.space();
        match *self.chars.peek()? {
            '"' => self.string().map(Value::Text),
            '{' | '[' => {
                // tool output is untrusted: do not let deep nesting overflow the stack
                if self.depth >= 64 {
                    return None;
                }
                self.depth += 1;
                let value = if self.chars.peek() == Some(&'{') { self.map() } else { self.list() };
                self.depth -= 1;
                value
            }
            _ => {
                let mut word = String::new();
                while self.chars.peek().is_some_and(|c| c.is_ascii_alphanumeric() || "+-.".contains(*c)) {
                    word.push(self.chars.next()?);
                }
                match word.as_str() {
                    "null" => Some(Value::Null),
                    "true" => Some(Value::Bool(true)),
                    "false" => Some(Value::Bool(false)),
                    other => other.parse().ok().map(Value::Number),
                }
            }
        }
    }

    fn map(&mut self) -> Option<Value> {
        self.chars.next();
        let mut pairs = Vec::new();
        if self.eat('}') {
            return Some(Value::Map(pairs));
        }
        loop {
            self.space();
            let key = self.string()?;
            if !self.eat(':') {
                return None;
            }
            pairs.push((key, self.value()?));
            if self.eat('}') {
                return Some(Value::Map(pairs));
            }
            if !self.eat(',') {
                return None;
            }
        }
    }

    fn list(&mut self) -> Option<Value> {
        self.chars.next();
        let mut items = Vec::new();
        if self.eat(']') {
            return Some(Value::List(items));
        }
        loop {
            items.push(self.value()?);
            if self.eat(']') {
                return Some(Value::List(items));
            }
            if !self.eat(',') {
                return None;
            }
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits: String = self.chars.by_ref().take(4).collect();
        u32::from_str_radix(&digits, 16).ok()
    }

    fn string(&mut self) -> Option<String> {
        if self.chars.next()? != '"' {
            return None;
        }
        let mut out = String::new();
        loop {
            match self.chars.next()? {
                '"' => return Some(out),
                '\\' => match self.chars.next()? {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' | 'b' | 'f' => {}
                    'u' => {
                        let mut code = self.hex4()?;
                        if (0xD800..0xDC00).contains(&code) {
                            self.chars.next();
                            self.chars.next();
                            code = 0x10000 + ((code - 0xD800) << 10) + (self.hex4()?.wrapping_sub(0xDC00) & 0x3FF);
                        }
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                    c => out.push(c),
                },
                c => out.push(c),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_an_event() {
        let v = parse(r#"{"type":"tool_use","input":{"command":"ls \"a\"\n"},"n":1.5,"l":[true,null]}"#).unwrap();
        assert_eq!(v.get("type").unwrap().str(), Some("tool_use"));
        assert_eq!(v.get("input").unwrap().get("command").unwrap().str(), Some("ls \"a\"\n"));
        assert_eq!(parse("not json"), None);
        assert_eq!(parse(&"[".repeat(100_000)), None);
    }
}
