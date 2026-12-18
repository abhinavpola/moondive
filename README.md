# Moondive

A fast, native macOS computer-use desktop agent written in Rust and Swift, built around OpenAI's persistent Responses WebSocket API (`gpt-6.1-terra` / `gpt-6.2-sol`), ScreenCaptureKit (`SCStream`), macOS Accessibility (`AXUIElement`), and local Apple Silicon voice recognition (**NVIDIA Parakeet TDT 0.6B v3** + **Silero VAD v4** + **Pipecat Smart Turn v3.2** + **Apple SpeechAnalyzer**).

## Architecture

- **Persistent Responses WebSocket** (`src/ws.rs`, `src/protocol.rs`): Single warm connection with `stream_id`, `previous_response_id` chaining, `generate: false` warmup, mid-turn `response.steer` barge-in, automatic session self-healing, and auto-compaction ahead of the 272K context pricing cliff.
- **Zero-copy ScreenCaptureKit Ring Buffer** (`src/capture.rs`): Persistent logical-resolution `SCStream` with adaptive frame-diff settling (`capture_settled`), SIMD bilinear downscaling (`fast_image_resize`), and 1:1 native hi-res zoom crops (`inspect_crop`) — ~8.8 ms total capture + scale + JPEG encode at 768 patches.
- **macOS Accessibility + Native Input** (`src/ax.rs`, `src/macos.rs`): Frontmost app `AXUIElement` tree inspection (`inspect_ui`) mapped directly into screenshot coordinates, `CGEvent` input injection, safety gates for destructive shortcuts & API `pending_safety_checks`, and instant physical mouse / double-Escape preemption.
- **Ultra-Low-Latency Local Voice Pipeline** (`src/stt.rs`, `src/turn.rs`, `macos/MoondiveHUD.swift`):
  - **Direct `ort` Parakeet TDT 0.6B v3 (int8 ONNX)** with Apple Silicon P-core thread pinning & TDT duration-skip decoding (~101 ms warm / 36× realtime for 3.6 s audio).
  - **Speculative Parallel Pipeline**: Zero-JSON PCM16 streaming (`@A:<b64>`) straight from the `AVAudioEngine` tap (480-sample buffer, no main-thread hop) → Silero VAD v4 → speculative Parakeet transcription kicked off at 120 ms silence in parallel with Smart Turn v3.2 (~193 ms end-of-speech → transcript ready).
  - Supports `--no-smart-turn` for pure Silero endpointing or Apple's built-in macOS 26 `SpeechAnalyzer`.
- **Native Floating Glass HUD & Click Overlay** (`macos/MoondiveHUD.swift`): Non-activating menu bar accessory (`LSUIElement`), global hotkeys (`⌥Space` HUD, `⌥⇧Space` mic), click-through ripple overlay invisible to ScreenCaptureKit (`sharingType = .none`), inline safety confirmations, and live logs (`~/.moondive/hud.log`).

## Requirements

- macOS 26+ on Apple Silicon (M-series)
- Rust toolchain + Xcode Command Line Tools (`swiftc`)
- `OPENAI_API_KEY` in environment, `.env`, or `~/.moondive/.env`

## Quick Start

```bash
# 1. Set your API key (never committed; .env is gitignored)
echo 'OPENAI_API_KEY=sk-...' > .env

# 2. Build the Rust CLI + signed macOS menu bar app
./scripts/build-app.sh

# 3. Download offline voice models (~490 MB: Parakeet TDT v3 int8 + Silero VAD v4 + Smart Turn v3.2)
./target/release/moondive stt setup

# 4. Verify permissions, capture backend, and voice pipeline
./target/release/moondive doctor
./target/release/moondive stt test
./target/release/moondive bench --iters 5

# 5. Launch the floating HUD app
open target/release/Moondive.app
```

## CLI Usage

```bash
# Run a single desktop task (Esc x2 or move physical mouse to abort)
./target/release/moondive run "Open Calculator and compute 1337 * 42"

# Multi-task interactive chat keeping one warm WebSocket + prompt cache
./target/release/moondive chat

# Dry-run without clicking/typing
./target/release/moondive run --dry-run "Click the Apple menu"

# Inspect frontmost window's Accessibility tree
./target/release/moondive inspect

# Run NDJSON agent daemon directly (pass --no-smart-turn for pure Silero VAD speed)
./target/release/moondive agent
```

## Code Signing & Permissions

`scripts/build-app.sh` automatically signs `Moondive.app` with your `Apple Development` certificate if present (or override via `MOONDIVE_SIGN_ID="..."`), preserving macOS Screen Recording, Accessibility, and Microphone TCC permissions across rebuilds.
