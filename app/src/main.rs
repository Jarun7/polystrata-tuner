//! Local AI: one window that runs the model (PolyStrata) and opens Hermes Agent on it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod chat;
mod json;
mod md;
mod store;

use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui;

const POLY: &str = r"E:\AI\PolyStrata";
const MODEL: &str = "swift";
const PORT: u16 = 8080;
const CONTEXT: u32 = 131072; // Hermes Agent refuses anything under 64000
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn app_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn terminal_dir() -> PathBuf {
    PathBuf::from(POLY).join("terminal")
}

fn python() -> PathBuf {
    terminal_dir().join(r".venv\Scripts\python.exe")
}

/// True when the model server answers on its port.
fn server_ready() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], PORT));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let request = format!("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut head = [0u8; 32];
    stream.read(&mut head).map(|n| head[..n].windows(5).any(|w| w == b" 200 ")).unwrap_or(false)
}

fn find_config(prefix: &str) -> Option<PathBuf> {
    fs::read_dir(terminal_dir()).ok()?.flatten().map(|e| e.path()).find(|p| {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        name.starts_with(prefix) && name.contains(MODEL) && name.ends_with(".json")
    })
}

/// The number that follows "--max-context" in a run config, as a byte range.
fn context_span(json: &str) -> Option<(usize, usize)> {
    let flag = json.find("\"--max-context\"")? + "\"--max-context\"".len();
    let start = flag + json[flag..].find(|c: char| c.is_ascii_digit())?;
    let len = json[start..].find(|c: char| !c.is_ascii_digit())?;
    Some((start, start + len))
}

/// The tuner's result when it is big enough, else a 128K copy of the config setup wrote.
fn model_config() -> Result<PathBuf, String> {
    if let Some(tuned) = find_config("tuned-") {
        let json = fs::read_to_string(&tuned).map_err(|e| e.to_string())?;
        if context_span(&json).and_then(|(a, b)| json[a..b].parse::<u32>().ok()).is_some_and(|n| n >= CONTEXT) {
            return Ok(tuned);
        }
    }
    let base = find_config("strata-").ok_or("PolyStrata has no config for this model")?;
    let mut json = fs::read_to_string(base).map_err(|e| e.to_string())?;
    let (a, b) = context_span(&json).ok_or("the config has no --max-context")?;
    json.replace_range(a..b, &CONTEXT.to_string());
    let out = app_dir().join("app-config.json");
    fs::write(&out, json).map_err(|e| e.to_string())?;
    Ok(out)
}

fn start_server() -> Result<Child, String> {
    let log = File::create(app_dir().join("server.log")).map_err(|e| e.to_string())?;
    let errors = log.try_clone().map_err(|e| e.to_string())?;
    Command::new(python())
        .arg(terminal_dir().join(r"serve\server.py"))
        .args(["--engine", "strata", "--config"])
        .arg(model_config()?)
        .args(["--port", &PORT.to_string()])
        .current_dir(terminal_dir())
        .stdin(Stdio::null())
        .stdout(log)
        .stderr(errors)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| e.to_string())
}

fn find_hermes() -> Option<PathBuf> {
    let local = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join(r"hermes\bin");
    ["hermes.exe", "hermes.cmd"].iter().map(|n| local.join(n)).find(|p| p.exists())
}

struct App {
    child: Option<Child>,
    ready: Arc<AtomicBool>,
    message: String,
    first_frame: bool,
    history: Vec<chat::Turn>,
    input: String,
    reply: Option<Arc<Mutex<chat::Reply>>>,
    cancel: Arc<AtomicBool>,
    think_longer: bool,
    agent_mode: bool,
    agent: Arc<Mutex<agent::Session>>,
    hermes: Arc<agent::Slot>,
    /// the saved chat on screen (None until it has something to save)
    chat_id: Option<String>,
    title: String,
    chats: Vec<store::Saved>,
    renaming: Option<(String, String)>,
    was_busy: bool,
}

impl App {
    fn new(ctx: egui::Context) -> Self {
        let ready = Arc::new(AtomicBool::new(false));
        let flag = ready.clone();
        std::thread::spawn(move || loop {
            flag.store(server_ready(), Ordering::Relaxed);
            ctx.request_repaint();
            std::thread::sleep(Duration::from_secs(2));
        });
        App {
            child: None,
            ready,
            message: String::new(),
            first_frame: true,
            history: Vec::new(),
            input: String::new(),
            reply: None,
            cancel: Arc::new(AtomicBool::new(false)),
            think_longer: false,
            agent_mode: false,
            agent: Arc::default(),
            hermes: Arc::default(),
            chat_id: None,
            title: String::new(),
            chats: store::list(&chats_dir()),
            renaming: None,
            was_busy: false,
        }
    }

    fn running(&mut self) -> bool {
        self.child.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    fn start(&mut self) {
        if server_ready() || self.running() {
            return;
        }
        match start_server() {
            Ok(child) => {
                self.child = Some(child);
                self.message.clear();
            }
            Err(e) => self.message = format!("Could not start the model: {e}"),
        }
    }

    /// Stops only the process tree this window started.
    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = Command::new("taskkill")
                .args(["/PID", &child.id().to_string(), "/T", "/F"])
                .creation_flags(CREATE_NO_WINDOW)
                .status();
            let _ = child.wait();
            self.message.clear();
        } else if self.ready.load(Ordering::Relaxed) {
            self.message = "This model was started outside the app. Close its window to stop it.".into();
        }
    }

    /// Both modes share the one loaded model, so only one of them may be using it.
    fn busy(&self) -> bool {
        self.reply.is_some() || self.agent.lock().unwrap().busy
    }

    fn items(&self) -> Vec<agent::Item> {
        if self.agent_mode {
            self.agent.lock().unwrap().items.clone()
        } else {
            self.history
                .iter()
                .map(|t| if t.user { agent::Item::User(t.text.clone()) } else { agent::Item::Answer(t.text.clone()) })
                .collect()
        }
    }

    /// Writes the chat on screen to disk (nothing is written for an empty one).
    fn save(&mut self) {
        let items = self.items();
        let Some(first) = items.iter().find_map(|i| match i {
            agent::Item::User(text) => Some(text.clone()),
            _ => None,
        }) else {
            return;
        };
        let id = self.chat_id.get_or_insert_with(|| store::now().to_string()).clone();
        if self.title.is_empty() {
            self.title = store::title_from(&first);
        }
        let chat = store::Saved {
            id,
            title: self.title.clone(),
            agent: self.agent_mode,
            updated: store::now(),
            hermes_session: self.agent.lock().unwrap().id.clone(),
            items,
        };
        if let Err(e) = store::save(&chats_dir(), &chat) {
            self.message = format!("Could not save this chat: {e}");
        }
        self.chats = store::list(&chats_dir());
    }

    fn clear_chat(&mut self) {
        self.history.clear();
        *self.agent.lock().unwrap() = agent::Session::default();
        self.chat_id = None;
        self.title.clear();
        self.message.clear();
    }

    fn new_chat(&mut self, agent_mode: bool) {
        self.save();
        self.clear_chat();
        self.agent_mode = agent_mode;
    }

    fn open_chat(&mut self, id: &str) {
        self.save();
        let Some(chat) = store::load(&chats_dir(), id) else {
            self.message = "That chat could not be read.".into();
            self.chats = store::list(&chats_dir());
            return;
        };
        self.clear_chat();
        self.agent_mode = chat.agent;
        if chat.agent {
            let mut session = self.agent.lock().unwrap();
            session.items = chat.items;
            session.id = chat.hermes_session;
        } else {
            self.history = chat
                .items
                .into_iter()
                .filter_map(|i| match i {
                    agent::Item::User(text) => Some(chat::Turn { user: true, text }),
                    agent::Item::Answer(text) => Some(chat::Turn { user: false, text }),
                    _ => None,
                })
                .collect();
        }
        self.chat_id = Some(chat.id);
        self.title = chat.title;
    }

    fn rename(&mut self, id: &str, title: &str) {
        let title = title.trim();
        if title.is_empty() {
            return;
        }
        if self.chat_id.as_deref() == Some(id) {
            self.title = title.to_string();
            self.save();
        } else if let Some(mut chat) = store::load(&chats_dir(), id) {
            chat.title = title.to_string();
            let _ = store::save(&chats_dir(), &chat);
            self.chats = store::list(&chats_dir());
        }
    }

    fn delete(&mut self, id: &str) {
        store::delete(&chats_dir(), id);
        if self.chat_id.as_deref() == Some(id) {
            self.clear_chat();
        }
        self.chats = store::list(&chats_dir());
    }

    fn send_to_agent(&mut self, ctx: &egui::Context) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.busy() || !self.ready.load(Ordering::Relaxed) {
            return;
        }
        let Some(exe) = find_hermes() else {
            self.message = "Hermes Agent is not installed. Run install.bat first.".into();
            return;
        };
        let ctx = ctx.clone();
        agent::send(
            &self.hermes,
            &exe,
            &app_dir().join("workspace"),
            &app_dir().join("hermes.log"),
            self.agent.clone(),
            text,
            move || ctx.request_repaint(),
        );
        self.input.clear();
        self.save();
    }

    fn send(&mut self, ctx: &egui::Context) {
        if self.agent_mode {
            return self.send_to_agent(ctx);
        }
        let text = self.input.trim().to_string();
        if text.is_empty() || self.busy() || !self.ready.load(Ordering::Relaxed) {
            return;
        }
        self.input.clear();
        self.history.push(chat::Turn { user: true, text });
        self.cancel = Arc::new(AtomicBool::new(false));
        let effort = if self.think_longer { "xhigh" } else { "low" };
        let ctx = ctx.clone();
        self.reply = Some(chat::send(PORT, &self.history, effort, self.cancel.clone(), move || ctx.request_repaint()));
        self.save();
    }

    /// Moves a finished answer into the conversation.
    fn collect(&mut self) {
        let Some(reply) = &self.reply else { return };
        let finished = {
            let r = reply.lock().unwrap();
            r.done.then(|| (r.text.clone(), r.error.clone()))
        };
        let Some((text, error)) = finished else { return };
        self.reply = None;
        if let Some(error) = error {
            self.message = format!("The model returned an error: {error}");
        }
        if text.is_empty() {
            // nothing came back: put the question back in the box so it can be sent again
            if let Some(turn) = self.history.pop() {
                self.input = turn.text;
            }
        } else {
            self.history.push(chat::Turn { user: false, text });
        }
    }
}

fn chats_dir() -> PathBuf {
    app_dir().join("chats")
}

const ACCENT: egui::Color32 = egui::Color32::from_rgb(99, 102, 241);
const BACKGROUND: egui::Color32 = egui::Color32::from_rgb(17, 18, 23);
const SIDEBAR: egui::Color32 = egui::Color32::from_rgb(13, 14, 18);
const SURFACE: egui::Color32 = egui::Color32::from_rgb(27, 29, 36);
const MUTED: egui::Color32 = egui::Color32::from_rgb(140, 144, 160);
const GOOD: egui::Color32 = egui::Color32::from_rgb(52, 211, 153);
const BUSY: egui::Color32 = egui::Color32::from_rgb(251, 191, 36);
const BAD: egui::Color32 = egui::Color32::from_rgb(248, 113, 113);
const TEXT: egui::Color32 = egui::Color32::from_rgb(236, 237, 242);

fn theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BACKGROUND;
    visuals.window_fill = SURFACE;
    visuals.extreme_bg_color = SURFACE;
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.6);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, ACCENT);
    let rounding = egui::Rounding::same(8.0);
    for widget in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
    ] {
        widget.rounding = rounding;
    }
    visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(36, 39, 49);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(36, 39, 49);
    visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(52, 56, 70);
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, ACCENT);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.button_padding = egui::vec2(12.0, 6.0);
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    for (name, size) in [
        (egui::TextStyle::Heading, 19.0),
        (egui::TextStyle::Body, 14.5),
        (egui::TextStyle::Button, 13.5),
        (egui::TextStyle::Small, 11.5),
    ] {
        style.text_styles.insert(name, egui::FontId::proportional(size));
    }
    ctx.set_style(style);
}

/// A plain message: yours on the right in the accent colour (or a short status line).
fn bubble(ui: &mut egui::Ui, user: bool, text: &str, color: egui::Color32) {
    let widest = ui.available_width() * 0.8 - 28.0;
    let font = egui::TextStyle::Body.resolve(ui.style());
    let width = ui.fonts(|f| f.layout(text.to_owned(), font, color, widest).size().x);
    let frame = egui::Frame::none()
        .fill(if user { ACCENT } else { SURFACE })
        .rounding(14.0)
        .inner_margin(egui::Margin::symmetric(14.0, 10.0));
    let side = if user { egui::Align::Max } else { egui::Align::Min };
    ui.with_layout(egui::Layout::top_down(side), |ui| {
        frame.show(ui, |ui| {
            ui.allocate_ui_with_layout(egui::vec2(width.ceil() + 1.0, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.add(egui::Label::new(egui::RichText::new(text).color(color)).wrap().selectable(true));
            });
        });
    });
    ui.add_space(4.0);
}

/// The model's reply, with Markdown drawn and a Copy button once it is finished.
fn reply_bubble(ui: &mut egui::Ui, text: &str, finished: bool) {
    let inner = (ui.available_width() - 30.0).max(120.0);
    egui::Frame::none().fill(SURFACE).rounding(14.0).inner_margin(egui::Margin::symmetric(14.0, 10.0)).show(ui, |ui| {
        ui.set_width(inner);
        md::render(ui, text, TEXT);
        if finished && ui.small_button("Copy").clicked() {
            ui.ctx().copy_text(text.to_string());
        }
    });
    ui.add_space(4.0);
}

/// One step the agent took: the command or file, and what came back.
fn tool_card(ui: &mut egui::Ui, index: usize, name: &str, input: &str, output: &str, done: bool, failed: bool) {
    let (mark, color) = match (done, failed) {
        (false, _) => ("running", BUSY),
        (true, false) => ("done", GOOD),
        (true, true) => ("failed", BAD),
    };
    egui::Frame::none()
        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(48, 52, 66)))
        .rounding(10.0)
        .inner_margin(egui::Margin::symmetric(12.0, 8.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(name).strong().color(ACCENT));
                ui.label(egui::RichText::new(mark).small().color(color));
            });
            ui.add(egui::Label::new(egui::RichText::new(input).monospace()).wrap().selectable(true));
            if !output.is_empty() {
                egui::CollapsingHeader::new("Output").id_salt(("output", index)).show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(output).monospace().color(MUTED)).wrap().selectable(true));
                });
            }
        });
    ui.add_space(4.0);
}

/// Hermes waiting for your decision. Returns the option clicked.
fn approval_card(ui: &mut egui::Ui, title: &str, command: &str, options: &[(String, String)], choice: &Option<String>) -> Option<String> {
    let mut clicked = None;
    egui::Frame::none()
        .fill(egui::Color32::from_rgb(40, 33, 14))
        .stroke(egui::Stroke::new(1.0_f32, BUSY))
        .rounding(10.0)
        .inner_margin(egui::Margin::symmetric(12.0, 10.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(egui::RichText::new("Hermes needs your permission").strong().color(BUSY));
            ui.label(egui::RichText::new(title).color(TEXT));
            if !command.is_empty() {
                ui.add(egui::Label::new(egui::RichText::new(command).monospace().color(CODE)).wrap().selectable(true));
            }
            match choice {
                Some(choice) => {
                    ui.label(egui::RichText::new(format!("You chose: {choice}")).small().color(MUTED));
                }
                None => {
                    ui.horizontal_wrapped(|ui| {
                        for (id, name) in options {
                            let deny = id.starts_with("deny");
                            let label = egui::RichText::new(name).color(if deny { TEXT } else { egui::Color32::WHITE });
                            let button = egui::Button::new(label).fill(if deny { egui::Color32::from_rgb(70, 40, 44) } else { egui::Color32::from_rgb(30, 110, 80) });
                            if ui.add(button).clicked() {
                                clicked = Some(id.clone());
                            }
                        }
                    });
                }
            }
        });
    ui.add_space(4.0);
    clicked
}

const CODE: egui::Color32 = egui::Color32::from_rgb(251, 207, 232);

/// Windows' own font as a fallback, so symbols such as the rupee sign show.
fn add_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for (name, file) in [("segoe", "segoeui.ttf"), ("symbols", "seguisym.ttf"), ("emoji", "seguiemj.ttf")] {
        let Ok(bytes) = fs::read(PathBuf::from(r"C:\Windows\Fonts").join(file)) else { continue };
        fonts.font_data.insert(name.into(), egui::FontData::from_owned(bytes));
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(family).or_default().push(name.into());
        }
    }
    ctx.set_fonts(fonts);
}

fn short(text: &str, most: usize) -> String {
    let mut out: String = text.chars().take(most).collect();
    if text.chars().count() > most {
        out.push_str("...");
    }
    out
}

fn thousands(n: u64) -> String {
    if n >= 1000 { format!("{}K", n / 1000) } else { n.to_string() }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if std::mem::take(&mut self.first_frame) {
            self.start();
        }
        let ready = self.ready.load(Ordering::Relaxed);
        let running = self.running();
        let status = if ready {
            "Ready"
        } else if running {
            "Loading the model, about a minute..."
        } else if self.child.is_some() {
            "The model stopped. See server.log beside the app."
        } else {
            "Model is not running"
        };

        self.collect();
        let busy = self.busy();
        if self.was_busy && !busy {
            self.save();
        }
        self.was_busy = busy;

        let button = |ui: &mut egui::Ui, enabled: bool, text: &str| ui.add_enabled(enabled, egui::Button::new(text)).clicked();
        let primary = |ui: &mut egui::Ui, enabled: bool, text: &str| {
            let label = egui::RichText::new(text).color(egui::Color32::WHITE).strong();
            ui.add_enabled(enabled, egui::Button::new(label).fill(ACCENT).min_size(egui::vec2(96.0, 30.0))).clicked()
        };
        let bar = egui::Frame::none().fill(BACKGROUND).inner_margin(egui::Margin::symmetric(16.0, 12.0));

        // saved chats
        let mut open = None;
        let mut remove = None;
        let mut rename_to = None;
        let side = egui::Frame::none().fill(SIDEBAR).inner_margin(egui::Margin::symmetric(10.0, 12.0));
        egui::SidePanel::left("chats").frame(side).exact_width(200.0).resizable(false).show(ctx, |ui| {
            if ui.add_enabled(!busy, egui::Button::new("+  New chat").min_size(egui::vec2(ui.available_width(), 30.0))).clicked() {
                let mode = self.agent_mode;
                self.new_chat(mode);
            }
            ui.add_space(4.0);
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                if self.chats.is_empty() {
                    ui.label(egui::RichText::new("Your chats are saved here.").small().color(MUTED));
                }
                for chat in &self.chats {
                    if let Some((id, text)) = &mut self.renaming {
                        if *id == chat.id {
                            let field = ui.add(egui::TextEdit::singleline(text).desired_width(f32::INFINITY));
                            field.request_focus();
                            if field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                rename_to = Some((id.clone(), text.clone()));
                            } else if field.lost_focus() {
                                rename_to = Some((id.clone(), String::new()));
                            }
                            continue;
                        }
                    }
                    let current = self.chat_id.as_deref() == Some(chat.id.as_str());
                    let label = format!("{}{}", if chat.agent { "\u{2699} " } else { "" }, short(&chat.title, 24));
                    let row = ui.add_enabled(
                        !busy,
                        egui::SelectableLabel::new(current, label),
                    );
                    if row.clicked() && !current {
                        open = Some(chat.id.clone());
                    }
                    row.context_menu(|ui| {
                        if ui.button("Rename").clicked() {
                            self.renaming = Some((chat.id.clone(), chat.title.clone()));
                            ui.close_menu();
                        }
                        ui.menu_button("Delete", |ui| {
                            if ui.button("Yes, delete this chat").clicked() {
                                remove = Some(chat.id.clone());
                                ui.close_menu();
                            }
                        });
                    });
                }
            });
        });
        if let Some((id, title)) = rename_to {
            self.renaming = None;
            self.rename(&id, &title);
        }
        if let Some(id) = open {
            self.open_chat(&id);
        }
        if let Some(id) = remove {
            self.delete(&id);
        }

        egui::TopBottomPanel::top("controls").frame(bar).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Local AI");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(status).color(MUTED).small());
                    let light = if ready { GOOD } else if running { BUSY } else { MUTED };
                    let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot.center(), 4.5, light);
                });
            });
            ui.horizontal_wrapped(|ui| {
                if ready || running {
                    if button(ui, true, "Stop model") {
                        self.stop();
                    }
                } else if button(ui, true, "Start model") {
                    self.start();
                }
                if button(ui, ready, "Speed monitor") {
                    let _ = Command::new("explorer").arg(format!("http://127.0.0.1:{PORT}/")).spawn();
                }
            });
            ui.horizontal(|ui| {
                let mut mode = self.agent_mode;
                ui.add_enabled_ui(!busy, |ui| {
                    ui.selectable_value(&mut mode, false, "Simple chat");
                    ui.selectable_value(&mut mode, true, "Hermes Agent");
                });
                if mode != self.agent_mode {
                    // a chat belongs to one mode, so switching starts a fresh one
                    self.new_chat(mode);
                }
                if self.agent_mode {
                    ui.label(egui::RichText::new("Can run commands and edit files. It asks before risky ones.").small().color(BUSY));
                    if let Some((used, size)) = self.agent.lock().unwrap().context.filter(|(_, size)| *size > 0) {
                        ui.label(egui::RichText::new(format!("context {} / {}", thousands(used), thousands(size))).small().color(MUTED));
                    }
                }
            });
            if self.agent_mode {
                if let Some(error) = &self.agent.lock().unwrap().error {
                    ui.label(egui::RichText::new(error).color(BAD));
                }
            }
            if !self.message.is_empty() {
                ui.label(egui::RichText::new(&self.message).color(BUSY));
            }
        });

        egui::TopBottomPanel::bottom("input").frame(bar).show(ctx, |ui| {
            let newline = egui::KeyboardShortcut::new(egui::Modifiers::SHIFT, egui::Key::Enter);
            let field = ui.add(
                egui::TextEdit::multiline(&mut self.input)
                    .hint_text("Message the model...  (Shift+Enter for a new line)")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .margin(egui::Margin::symmetric(12.0, 10.0))
                    .return_key(newline),
            );
            let enter = field.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
            ui.horizontal(|ui| {
                if !self.agent_mode {
                    ui.checkbox(&mut self.think_longer, "Think longer");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if busy {
                        if primary(ui, true, "Stop") {
                            agent::stop(&self.hermes, &self.agent);
                            self.cancel.store(true, Ordering::Relaxed);
                        }
                    } else if primary(ui, ready, "Send") || enter {
                        self.message.clear();
                        self.send(ctx);
                    }
                });
            });
        });

        let body = egui::Frame::none().fill(BACKGROUND).inner_margin(egui::Margin::symmetric(16.0, 4.0));
        let mut decision = None;
        egui::CentralPanel::default().frame(body).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).stick_to_bottom(true).show(ui, |ui| {
                if self.agent_mode {
                    let session = self.agent.lock().unwrap();
                    if session.items.is_empty() {
                        ui.add_space(ui.available_height() * 0.35);
                        ui.vertical_centered(|ui| {
                            ui.heading("Give Hermes a task");
                            let note = "Its commands and results appear here. It starts in the app's workspace folder.";
                            ui.label(egui::RichText::new(note).color(MUTED));
                        });
                    }
                    let last = session.items.len().saturating_sub(1);
                    for (index, item) in session.items.iter().enumerate() {
                        match item {
                            agent::Item::User(text) => bubble(ui, true, text, TEXT),
                            agent::Item::Answer(text) => reply_bubble(ui, text, !(session.busy && index == last)),
                            agent::Item::Tool { name, input, output, done, failed, .. } => {
                                tool_card(ui, index, name, input, output, *done, *failed)
                            }
                            agent::Item::Approval { title, command, options, choice, .. } => {
                                if let Some(id) = approval_card(ui, title, command, options, choice) {
                                    decision = Some((index, id));
                                }
                            }
                        }
                    }
                    if session.busy && !session.waiting_for_you() && !matches!(session.items.last(), Some(agent::Item::Answer(_))) {
                        bubble(ui, false, "Working...", MUTED);
                    }
                } else {
                    if self.history.is_empty() {
                        ui.add_space(ui.available_height() * 0.35);
                        ui.vertical_centered(|ui| {
                            ui.heading("How can I help?");
                            ui.label(egui::RichText::new("Runs on your PC. Nothing leaves it from this chat.").color(MUTED));
                        });
                    }
                    for turn in &self.history {
                        if turn.user {
                            bubble(ui, true, &turn.text, TEXT);
                        } else {
                            reply_bubble(ui, &turn.text, true);
                        }
                    }
                    if let Some(reply) = &self.reply {
                        let r = reply.lock().unwrap();
                        if !r.text.is_empty() {
                            reply_bubble(ui, &r.text, false);
                        } else {
                            bubble(ui, false, if r.thinking { "Thinking..." } else { "Reading your message..." }, MUTED);
                        }
                    }
                }
            });
        });
        if let Some((index, id)) = decision {
            agent::answer(&self.hermes, &self.agent, index, &id);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        agent::stop(&self.hermes, &self.agent);
        self.save();
        agent::shutdown(&self.hermes);
        self.stop();
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([860.0, 660.0]).with_min_inner_size([640.0, 380.0]),
        ..Default::default()
    };
    eframe::run_native("Local AI", options, Box::new(|cc| {
        add_fonts(&cc.egui_ctx);
        theme(&cc.egui_ctx);
        Ok(Box::new(App::new(cc.egui_ctx.clone())))
    }))
}
