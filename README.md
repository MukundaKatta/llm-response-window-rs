# llm-response-window

A small, dependency-light Rust library that maintains a **sliding window of the most recent LLM responses** along with optional per-response metadata. It is handy for repetition/loop detection, lightweight sentiment or length tracking, and building a rolling context summary over the course of an agent session.

The window keeps only the last `N` responses: once it is full, pushing a new response evicts the oldest one. Every response is assigned a monotonically increasing sequence number so you can reason about ordering even after eviction.

## Features

- Fixed-capacity sliding window backed by a `VecDeque` (O(1) push and eviction).
- Optional arbitrary JSON metadata per response (via `serde_json::Value`), e.g. the model name, token counts, or latency.
- Monotonic sequence numbers that keep incrementing across evictions.
- Built-in helpers for common analyses:
  - `latest()` / `oldest()` — most recent and earliest retained response text.
  - `last_two_identical()` — quick repetition/loop check on the two newest responses.
  - `avg_word_count()` — average word count across the window.
  - `texts()` / `all()` — borrow the retained texts or full entries.
  - `len()`, `is_empty()`, `is_full()`, `capacity()`, `clear()`.

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
llm-response-window = { git = "https://github.com/MukundaKatta/llm-response-window-rs" }
```

## Usage

```rust
use llm_response_window::ResponseWindow;

let mut w = ResponseWindow::new(3);
w.push("Hello, how can I help?");
w.push("Sure, let me look that up.");
w.push("Here are the results.");
w.push("Is there anything else?");

assert_eq!(w.len(), 3);                            // capacity reached, oldest evicted
assert_eq!(w.latest(), Some("Is there anything else?"));
```

Attaching metadata to a response:

```rust
use llm_response_window::ResponseWindow;
use serde_json::json;

let mut w = ResponseWindow::new(8);
w.push_with_meta(
    "Here are the results.",
    Some(json!({ "model": "claude-opus-4-7", "tokens": 42 })),
);

let entry = w.all().next().unwrap();
assert_eq!(entry.metadata.as_ref().unwrap()["tokens"], 42);
```

Detecting a repeated response (a simple loop guard):

```rust
use llm_response_window::ResponseWindow;

let mut w = ResponseWindow::new(4);
w.push("I'm not sure I understand.");
w.push("I'm not sure I understand.");

if w.last_two_identical() {
    // the model just repeated itself; break the loop or reprompt
}
```

## Public API overview

| Item | Description |
| --- | --- |
| `ResponseWindow::new(capacity)` | Create a window holding at most `capacity` responses. |
| `push(text)` | Append a response (no metadata). |
| `push_with_meta(text, meta)` | Append a response with optional JSON metadata. |
| `latest()` / `oldest()` | Borrow the newest / oldest retained text. |
| `all()` | Iterate over `ResponseEntry` values (`seq`, `text`, `metadata`). |
| `texts()` | Collect the retained texts into a `Vec<&str>`. |
| `last_two_identical()` | `true` if the two newest responses are identical. |
| `avg_word_count()` | Average word count across the window. |
| `len()` / `is_empty()` / `is_full()` / `capacity()` / `clear()` | Window state and management. |

Each retained response is a `ResponseEntry { seq, text, metadata }`, and `ResponseEntry::word_count()` returns the word count of its text.

## Tech stack

- **Language:** Rust (edition 2021)
- **Dependencies:** [`serde_json`](https://crates.io/crates/serde_json) for the optional per-response metadata.

## Development

```bash
cargo build
cargo test
```

## License

Licensed under the MIT License.
