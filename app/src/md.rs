//! Markdown for chat replies: headings, lists, quotes, code blocks, bold, italic and inline code.

use eframe::egui;

#[derive(Debug, PartialEq)]
pub enum Block {
    Heading(usize, String),
    Bullet(String, String), // marker, text
    Quote(String),
    Code(String, String), // language, code
    Rule,
    Paragraph(String),
}

pub fn parse(text: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut lines = text.lines().peekable();
    let mut paragraph: Vec<&str> = Vec::new();
    fn flush(paragraph: &mut Vec<&str>, blocks: &mut Vec<Block>) {
        if !paragraph.is_empty() {
            blocks.push(Block::Paragraph(paragraph.join("\n")));
            paragraph.clear();
        }
    }
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            flush(&mut paragraph, &mut blocks);
            let mut code = Vec::new();
            // a reply still being written has no closing fence yet; the rest is code
            for next in lines.by_ref() {
                if next.trim_start().starts_with("```") {
                    break;
                }
                code.push(next);
            }
            blocks.push(Block::Code(rest.trim().to_string(), code.join("\n")));
        } else if trimmed.is_empty() {
            flush(&mut paragraph, &mut blocks);
        } else if let Some(level) = heading_level(trimmed) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Heading(level, trimmed[level..].trim().to_string()));
        } else if matches!(trimmed, "---" | "***" | "___") {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Rule);
        } else if let Some(rest) = trimmed.strip_prefix('>') {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Quote(rest.trim().to_string()));
        } else if let Some((marker, rest)) = bullet(trimmed) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Bullet(marker, rest.to_string()));
        } else {
            paragraph.push(line);
        }
    }
    flush(&mut paragraph, &mut blocks);
    blocks
}

fn heading_level(line: &str) -> Option<usize> {
    let level = line.chars().take_while(|&c| c == '#').count();
    (1..=6).contains(&level).then_some(level).filter(|&l| line[l..].starts_with(' '))
}

fn bullet(line: &str) -> Option<(String, &str)> {
    for marker in ["- ", "* ", "+ "] {
        if let Some(rest) = line.strip_prefix(marker) {
            return Some(("\u{2022}".to_string(), rest));
        }
    }
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    if (1..=3).contains(&digits) && line[digits..].starts_with(". ") {
        return Some((format!("{}.", &line[..digits]), &line[digits + 2..]));
    }
    None
}

#[derive(Debug, PartialEq, Clone, Copy, Default)]
pub struct Style {
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
}

/// Splits a line of text into runs by **bold**, *italic* and `code`; links keep just their words.
pub fn spans(text: &str) -> Vec<(String, Style)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<(String, Style)> = Vec::new();
    let mut plain = String::new();
    let mut i = 0;
    let push = |out: &mut Vec<(String, Style)>, plain: &mut String| {
        if !plain.is_empty() {
            out.push((std::mem::take(plain), Style::default()));
        }
    };
    while i < chars.len() {
        let find = |from: usize, pattern: &[char]| (from..chars.len().saturating_sub(pattern.len() - 1)).find(|&j| chars[j..].starts_with(pattern));
        if chars[i] == '`' {
            if let Some(end) = find(i + 1, &['`']) {
                push(&mut out, &mut plain);
                out.push((chars[i + 1..end].iter().collect(), Style { code: true, ..Style::default() }));
                i = end + 1;
                continue;
            }
        } else if chars[i..].starts_with(&['*', '*']) {
            if let Some(end) = find(i + 2, &['*', '*']).filter(|&e| e > i + 2) {
                push(&mut out, &mut plain);
                out.push((chars[i + 2..end].iter().collect(), Style { bold: true, ..Style::default() }));
                i = end + 2;
                continue;
            }
        } else if chars[i] == '*' && chars.get(i + 1).is_some_and(|c| !c.is_whitespace() && *c != '*') {
            if let Some(end) = find(i + 1, &['*']).filter(|&e| !chars[e - 1].is_whitespace()) {
                push(&mut out, &mut plain);
                out.push((chars[i + 1..end].iter().collect(), Style { italic: true, ..Style::default() }));
                i = end + 1;
                continue;
            }
        } else if chars[i] == '[' {
            // [words](address) shows just the words
            if let Some(close) = find(i + 1, &[']']).filter(|&c| chars.get(c + 1) == Some(&'(')) {
                if let Some(end) = find(close + 2, &[')']) {
                    plain.extend(&chars[i + 1..close]);
                    i = end + 1;
                    continue;
                }
            }
        }
        plain.push(chars[i]);
        i += 1;
    }
    push(&mut out, &mut plain);
    out
}

const BOLD: egui::Color32 = egui::Color32::WHITE;
const CODE_TEXT: egui::Color32 = egui::Color32::from_rgb(251, 207, 232);
const CODE_FILL: egui::Color32 = egui::Color32::from_rgb(12, 13, 17);
const RULE: egui::Color32 = egui::Color32::from_rgb(60, 64, 80);

fn job(text: &str, size: f32, color: egui::Color32, width: f32, heading: bool) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = width;
    for (run, style) in spans(text) {
        let mut format = egui::TextFormat {
            font_id: if style.code { egui::FontId::monospace(size - 1.0) } else { egui::FontId::proportional(size) },
            color: if style.code {
                CODE_TEXT
            } else if style.bold || heading {
                BOLD
            } else {
                color
            },
            italics: style.italic,
            ..Default::default()
        };
        if style.code {
            format.background = CODE_FILL;
        }
        job.append(&run, 0.0, format);
    }
    job
}

pub fn render(ui: &mut egui::Ui, text: &str, color: egui::Color32) {
    let width = ui.available_width();
    for block in parse(text) {
        match block {
            Block::Heading(level, text) => {
                let size = [22.0, 19.0, 17.0, 16.0, 15.0, 15.0][level - 1];
                ui.add(egui::Label::new(job(&text, size, color, width, true)).selectable(true));
            }
            Block::Paragraph(text) => {
                ui.add(egui::Label::new(job(&text, 14.5, color, width, false)).selectable(true));
            }
            Block::Bullet(marker, text) => {
                ui.horizontal_top(|ui| {
                    ui.add_space(8.0);
                    ui.label(egui::RichText::new(marker).color(color));
                    ui.add(egui::Label::new(job(&text, 14.5, color, (width - 40.0).max(60.0), false)).selectable(true));
                });
            }
            Block::Quote(text) => {
                ui.horizontal_top(|ui| {
                    let (bar, _) = ui.allocate_exact_size(egui::vec2(3.0, 18.0), egui::Sense::hover());
                    ui.painter().rect_filled(bar, 2.0, RULE);
                    ui.add(egui::Label::new(job(&text, 14.5, color.gamma_multiply(0.75), (width - 20.0).max(60.0), false)).selectable(true));
                });
            }
            Block::Rule => {
                ui.separator();
            }
            Block::Code(language, code) => {
                egui::Frame::none().fill(CODE_FILL).rounding(8.0).inner_margin(egui::Margin::same(10.0)).show(ui, |ui| {
                    ui.set_width((width - 20.0).max(60.0));
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(if language.is_empty() { "code" } else { &language }).small().color(RULE));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(code.clone());
                            }
                        });
                    });
                    egui::ScrollArea::horizontal().id_salt(code.len()).show(ui, |ui| {
                        ui.add(egui::Label::new(egui::RichText::new(&code).monospace().color(color)).extend().selectable(true));
                    });
                });
            }
        }
        ui.add_space(4.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_blocks() {
        let blocks = parse("# Title\n\nSome *words*\nmore\n\n- one\n2. two\n\n```rust\nlet x = 1;\n```\n> quoted\n---");
        assert_eq!(
            blocks,
            vec![
                Block::Heading(1, "Title".into()),
                Block::Paragraph("Some *words*\nmore".into()),
                Block::Bullet("\u{2022}".into(), "one".into()),
                Block::Bullet("2.".into(), "two".into()),
                Block::Code("rust".into(), "let x = 1;".into()),
                Block::Quote("quoted".into()),
                Block::Rule,
            ]
        );
    }

    #[test]
    fn an_unfinished_code_block_is_still_code() {
        assert_eq!(parse("```\nabc"), vec![Block::Code(String::new(), "abc".into())]);
    }

    #[test]
    fn reads_inline_styles() {
        let bold = Style { bold: true, ..Style::default() };
        let code = Style { code: true, ..Style::default() };
        assert_eq!(
            spans("a **b** `c*d` [e](http://x) 2*3"),
            vec![("a ".into(), Style::default()), ("b".into(), bold), (" ".into(), Style::default()), ("c*d".into(), code), (" e 2*3".into(), Style::default())]
        );
        assert_eq!(spans("**open"), vec![("**open".into(), Style::default())]);
    }
}
