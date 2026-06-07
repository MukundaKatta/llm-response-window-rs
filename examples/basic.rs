//! Minimal example of using `ResponseWindow` to track the most recent LLM
//! responses over a session.
//!
//! Run with: `cargo run --example basic`

use llm_response_window::ResponseWindow;
use serde_json::json;

fn main() {
    // Keep only the last 3 responses.
    let mut window = ResponseWindow::new(3);

    window.push("Hello, how can I help?");
    window.push_with_meta(
        "Let me look that up for you.",
        Some(json!({ "model": "demo", "tokens": 7 })),
    );
    window.push("Here are the results.");
    window.push("Is there anything else?"); // evicts the first response

    println!("Responses currently in the window ({}):", window.len());
    for entry in window.all() {
        match &entry.metadata {
            Some(meta) => println!("  #{} {:?}  [meta: {}]", entry.seq, entry.text, meta),
            None => println!("  #{} {:?}", entry.seq, entry.text),
        }
    }

    println!("Latest response: {:?}", window.latest());
    println!("Total responses pushed: {}", window.total_pushed());
    println!("Distinct responses in window: {}", window.distinct_count());
    println!("Average word count: {:.2}", window.avg_word_count());

    if window.last_two_identical() {
        println!("Warning: the model repeated its last response.");
    }
}
