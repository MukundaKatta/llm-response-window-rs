//! Integration tests exercising `ResponseWindow` through its public API,
//! the way a downstream crate would use it.

use llm_response_window::{ResponseEntry, ResponseWindow};
use serde_json::json;

#[test]
fn simulated_conversation_keeps_recent_slice() {
    let mut window = ResponseWindow::new(3);
    let turns = [
        "Hello, how can I help?",
        "Sure, let me look that up.",
        "Here are the results.",
        "Is there anything else?",
        "Goodbye!",
    ];
    for turn in turns {
        window.push(turn);
    }

    // Only the last three responses are retained.
    assert_eq!(window.len(), 3);
    assert_eq!(
        window.texts(),
        vec![
            "Here are the results.",
            "Is there anything else?",
            "Goodbye!"
        ]
    );
    assert_eq!(window.latest(), Some("Goodbye!"));
    assert_eq!(window.oldest(), Some("Here are the results."));

    // Five responses flowed through the window in total.
    assert_eq!(window.total_pushed(), 5);
}

#[test]
fn repetition_detection_via_distinct_and_last_two() {
    let mut window = ResponseWindow::new(4);
    window.push("I cannot help with that.");
    window.push("I cannot help with that.");

    assert!(window.last_two_identical());
    assert_eq!(window.distinct_count(), 1);

    window.push("Actually, here is the answer.");
    assert!(!window.last_two_identical());
    assert_eq!(window.distinct_count(), 2);
}

#[test]
fn metadata_round_trips_through_entries() {
    let mut window = ResponseWindow::new(2);
    window.push_with_meta(
        "response with usage",
        Some(json!({ "model": "demo", "tokens": 42 })),
    );

    let entry: &ResponseEntry = window.latest_entry().expect("entry present");
    assert_eq!(entry.text, "response with usage");
    let meta = entry.metadata.as_ref().expect("metadata present");
    assert_eq!(meta["model"], "demo");
    assert_eq!(meta["tokens"], 42);
}

#[test]
fn average_word_count_over_window() {
    let mut window = ResponseWindow::new(3);
    window.push("one two three four"); // 4
    window.push("one two"); // 2
    window.push("solo"); // 1
                         // mean = (4 + 2 + 1) / 3
    assert!((window.avg_word_count() - 7.0 / 3.0).abs() < 1e-9);
}

#[test]
fn clearing_then_reusing_continues_sequence() {
    let mut window = ResponseWindow::new(2);
    window.push("a");
    window.push("b");
    window.clear();
    assert!(window.is_empty());

    window.push("c");
    assert_eq!(window.latest_entry().unwrap().seq, 2);
    assert_eq!(window.total_pushed(), 3);
}
