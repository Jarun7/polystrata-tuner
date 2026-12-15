//! Local AI: one window that runs the model (PolyStrata) and opens Hermes Agent on it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod chat;
mod json;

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

    fn send_to_agent(&mut self, ctx: &egui::Context) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.busy() || !self.ready.load(Ordering::Relaxed) {
            return;
        }
        let Some(exe) = find_hermes() else {
            self.message = "Hermes Agent is not installed. Run install.bat first.".into();
            return;
        };
        let effort = if self.think_longer { "xhigh" } else { "low" };
        let ctx = ctx.clone();
        let sent = agent::send(
            &exe,
            &app_dir().join("workspace"),
            &app_dir().join("hermes.log"),
            self.agent.clone(),
            text,
            effort,
            move || ctx.request_repaint(),
        );
        match sent {
            Ok(()) => self.input.clear(),
            Err(e) => self.message = format!("Could not start Hermes: {e}"),
        }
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

const ACCENT: egui::Color32 = egui::Color32::from_rgb(99, 102, 241);
const BACKGROUND: egui::Color32 = egui::Color32::from_rgb(17, 18, 23);
const SURFACE: egui::Color32 = egui::Color32::from_rgb(27, 29, 36);
const MUTED: egui::Color32 = egui::Color32::from_rgb(140, 144, 160);
const GOOD: egui::Color32 = egui::Color32::from_rgb(52, 211, 153);
const BUSY: egui::Color32 = egui::Color32::from_rgb(251, 191, 36);
const BAD: egui::Color32 = egui::Color32::from_rgb(248, 113, 113);

fn theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BACKGROUND;
    visuals.window_fill = SURFACE;
    visuals.extreme_bg_color = SURFACE;
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.6);
    visuals.selection.stroke = egui::Stroke::new(1.0, ACCENT);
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
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, ACCENT);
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

/// One message: yours on the right in the accent colour, the model's on the left.
fn bubble(ui: &mut egui::Ui, user: bool, text: &str, color: egui::Color32) {
    let widest = ui.available_width() * if user { 0.8 } else { 0.94 } - 28.0;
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
        let button = |ui: &mut egui::Ui, enabled: bool, text: &str| ui.add_enabled(enabled, egui::Button::new(text)).clicked();
        let primary = |ui: &mut egui::Ui, enabled: bool, text: &str| {
            let label = egui::RichText::new(text).color(egui::Color32::WHITE).strong();
            ui.add_enabled(enabled, egui::Button::new(label).fill(ACCENT).min_size(egui::vec2(96.0, 30.0))).clicked()
        };
        let bar = egui::Frame::none().fill(BACKGROUND).inner_margin(egui::Margin::symmetric(16.0, 12.0));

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
                let has_talk = if self.agent_mode { !self.agent.lock().unwrap().items.is_empty() } else { !self.history.is_empty() };
                if button(ui, has_talk && !self.busy(), "New chat") {
                    if self.agent_mode {
                        *self.agent.lock().unwrap() = agent::Session::default();
                    } else {
                        self.history.clear();
                    }
                    self.message.clear();
                }
            });
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.agent_mode, false, "Simple chat");
                ui.selectable_value(&mut self.agent_mode, true, "Hermes Agent");
                let other_busy = if self.agent_mode { self.reply.is_some() } else { self.agent.lock().unwrap().busy };
                if other_busy {
                    ui.label(egui::RichText::new("The model is busy in the other mode").small().color(MUTED));
                }
                if self.agent_mode {
                    ui.label(egui::RichText::new("Can run commands and edit files on this PC").small().color(BUSY));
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
                ui.checkbox(&mut self.think_longer, "Think longer");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.busy() {
                        if primary(ui, true, "Stop") {
                            agent::stop(&self.agent);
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
        egui::CentralPanel::default().frame(body).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).stick_to_bottom(true).show(ui, |ui| {
                let text_color = egui::Color32::from_rgb(236, 237, 242);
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
                    for (index, item) in session.items.iter().enumerate() {
                        match item {
                            agent::Item::User(text) => bubble(ui, true, text, text_color),
                            agent::Item::Answer(text) => bubble(ui, false, text, text_color),
                            agent::Item::Tool { name, input, output, done, failed } => {
                                tool_card(ui, index, name, input, output, *done, *failed)
                            }
                        }
                    }
                    if session.busy && !matches!(session.items.last(), Some(agent::Item::Answer(_))) {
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
                        bubble(ui, turn.user, &turn.text, egui::Color32::from_rgb(236, 237, 242));
                    }
                    if let Some(reply) = &self.reply {
                        let r = reply.lock().unwrap();
                        if !r.text.is_empty() {
                            bubble(ui, false, &r.text, egui::Color32::from_rgb(236, 237, 242));
                        } else {
                            bubble(ui, false, if r.thinking { "Thinking..." } else { "Reading your message..." }, MUTED);
                        }
                    }
                }
            });
        });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        agent::stop(&self.agent);
        self.stop();
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([620.0, 640.0]).with_min_inner_size([420.0, 360.0]),
        ..Default::default()
    };
    eframe::run_native("Local AI", options, Box::new(|cc| {
        add_fonts(&cc.egui_ctx);
        theme(&cc.egui_ctx);
        Ok(Box::new(App::new(cc.egui_ctx.clone())))
    }))
}
