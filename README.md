# Local AI

A small native Windows app (Rust, egui) that runs a local LLM and gives you one window to use it:
a chat, an agent that can work on your PC, and saved conversations. It is built around
[PolyStrata](https://github.com/simplexai-labs/PolyStrata)'s inference engine and
[Hermes Agent](https://hermesagent.com), and tuned for one machine: an AMD RX 9060 XT (16 GB), Ryzen 5 5600T, 32 GB RAM, Windows 11.

> **Status:** a personal project. The logic is covered by tests, but paths and the model are hardcoded for one setup (see [Requirements](#requirements)). It is not a general-purpose installer yet.

## Features

**One model, one window**
- Starts the model on launch and shows a status light (ready / loading / stopped). Stop and start it from the window.
- Simple chat and Hermes Agent share the same loaded model, so nothing is duplicated and only one request runs at a time.
- 128K context by default (Hermes needs at least 64K).
- Starts with Windows, with Desktop, Start menu and Startup shortcuts created by the installer.
- Speed monitor button opens the engine's own status page.

**Simple chat**
- Streams the reply as it is written.
- Markdown replies: headings, lists, quotes, bold, italic, inline code and code blocks with a Copy button.
- "Think longer" switch trades speed for deeper reasoning.
- Emoji and symbols (rupee sign etc.) through Windows' own fonts. Emoji are single-colour.
- Stop a reply at any time.

**Hermes Agent mode**
- Switch between Simple chat and Hermes Agent at the top of the window.
- Every step Hermes takes appears as a card: the command or file, running / done / failed, and its output.
- **Approval prompts.** When Hermes wants to run something it flags as risky, the window shows what it is and asks: *Allow once*, *Allow for session* or *Deny*. "Always allow" options are deliberately not offered.
- Stop asks Hermes to cancel; a second press ends its process.
- Shows context use (for example `context 13K / 131K`).
- Hermes keeps its memory of a conversation, including after the app is reopened.
- Starts in the app's `workspace` folder. This is a starting point, not a sandbox.

**Saved chats**
- Every conversation is saved automatically as a small JSON file in a `chats` folder next to the app.
- Sidebar to reopen, rename (right-click) or delete (right-click, then confirm) chats.
- A chat belongs to one mode; switching mode starts a new chat.

**Tuner** (`tuner.py`)
- Tries PolyStrata setting variants (threads, VRAM reserve, draft options and so on) on a separate port, three runs each, and records speed in `results.csv`.
- On this machine the one measured gain was about 6% from reserving 768 MiB of VRAM; other variants did not help.

## Requirements

- Windows 11 and an AMD GPU with enough VRAM for the model (developed on 16 GB).
- PolyStrata installed at `E:\AI\PolyStrata` with the Swift Qwen4-35B-A3B GGUF set up in it.
- Rust (to build): `cd app` then `cargo build --release`, and copy `app/target/release/local-ai.exe` next to `install.ps1`.
- The paths and model name are constants at the top of `app/src/main.rs`.

## Install

1. Build or place `local-ai.exe` next to `install.bat`.
2. Run `install.bat`. It installs Hermes Agent if missing (downloaded from hermesagent.com), points it at the local model (`http://127.0.0.1:8080/v1`, 128K context, compression on), creates shortcuts and starts the app.

Your existing Hermes config is backed up as `config.yaml.before-local-ai`.

## Safety notes

- Hermes Agent can run commands and change files on your PC. It asks before commands it considers dangerous, but ordinary commands run without asking.
- Nothing from the chat leaves your computer; the model runs locally on `127.0.0.1`.

## Known limits

- No image input, no tables in replies, no context compression in Simple chat.
- 128K context is the configured default; its speed and memory use have not been benchmarked here.
- The window layout has been checked in code and tests, not yet reviewed by eye on every screen size.

## Layout

| Path | What it is |
|---|---|
| `app/src/main.rs` | Window, theme, model start/stop, sidebar |
| `app/src/chat.rs` | Streaming client for the model's chat API |
| `app/src/agent.rs` | Hermes connection (ACP), steps and approval prompts |
| `app/src/md.rs` | Markdown rendering |
| `app/src/store.rs` | Saved chats |
| `app/src/json.rs` | Small JSON reader and writer |
| `install.ps1`, `install.bat` | One-click setup |
| `tuner.py` | PolyStrata settings tuner |
