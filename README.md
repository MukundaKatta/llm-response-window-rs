# llm-response-window

[![CI](https://github.com/MukundaKatta/llm-response-window-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-response-window-rs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](#license)

A tiny, dependency-light Rust crate that keeps a **sliding window of the most
recent LLM responses** in a conversation, along with optional structured
metadata.

It is handy for:

- **Repetition detection** — spotting when a model keeps emitting the same
  response (`last_two_identical`, `distinct_count`).
- **Lightweight session telemetry** — average response length, total responses
  seen so far (`avg_word_count`, `total_pushed`).
- **Bounded context tracking** — holding just the last *N* turns without letting
  memory grow without bound.

The window is backed by a `VecDeque`: pushing a new response when the window is
full evicts the oldest one in amortized O(1).

## Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
llm-response-window = "0.1"
serde_json = "1" # only needed if you attach metadata
```

## Usage

```rust
use llm_response_window::ResponseWindow;
use serde_json::json;

// Keep only the last 3 responses.
let mut window = ResponseWindow::new(3);

window.push("Hello, how can I help?");
window.push_with_meta(
    "Let me look that up for you.",
    Some(json!({ "model": "demo", "tokens": 7 })),
);
window.push("Here are the results.");
window.push("Is there anything else?"); // evicts the first response

assert_eq!(window.len(), 3);                       // window is full
assert_eq!(window.latest(), Some("Is there anything else?"));
assert_eq!(window.oldest(), Some("Let me look that up for you."));
assert_eq!(window.total_pushed(), 4);              // four responses seen in total

// Cheap repetition / verbosity signals.
let _distinct = window.distinct_count();
let _avg_words = window.avg_word_count();
```

A runnable version of this lives in [`examples/basic.rs`](examples/basic.rs):

```sh
cargo run --example basic
```

## API overview

### `ResponseWindow`

| Method | Description |
| --- | --- |
| `new(capacity)` | Create an empty window retaining at most `capacity` responses. A capacity of `0` retains nothing. |
| `push(text)` | Push a response with no metadata. |
| `push_with_meta(text, meta)` | Push a response with optional `serde_json::Value` metadata. |
| `len()` / `is_empty()` | Number of responses currently stored. |
| `capacity()` | Maximum retained responses. |
| `is_full()` | Whether the window is at capacity. |
| `total_pushed()` | Count of all responses ever pushed, including evicted ones. |
| `latest()` / `oldest()` | Text of the newest / oldest retained response. |
| `latest_entry()` | The newest entry (text + metadata). |
| `all()` | Iterator over entries, oldest to newest. |
| `texts()` | `Vec<&str>` of response texts, oldest to newest. |
| `last_two_identical()` | Whether the two newest responses are identical. |
| `distinct_count()` | Number of distinct response texts in the window. |
| `avg_word_count()` | Mean whitespace-separated word count across the window. |
| `clear()` | Drop all entries (the sequence counter is preserved). |

### `ResponseEntry`

Fields: `seq` (monotonic sequence number), `text`, and `metadata`
(`Option<serde_json::Value>`). Helper: `word_count()`.

## Development

```sh
cargo build
cargo test          # unit, integration, and doc tests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## License

Licensed under the [MIT License](LICENSE).
