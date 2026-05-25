/*!
llm-response-window: sliding window of recent LLM responses.

Keeps the last N responses from an LLM with metadata. Useful for repetition
detection, sentiment tracking, or building a summary context over a session.

```rust
use llm_response_window::ResponseWindow;

let mut w = ResponseWindow::new(3);
w.push("Hello, how can I help?");
w.push("Sure, let me look that up.");
w.push("Here are the results.");
w.push("Is there anything else?");
assert_eq!(w.len(), 3); // oldest evicted
assert_eq!(w.latest(), Some("Is there anything else?"));
```
*/

use std::collections::VecDeque;
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct ResponseEntry {
    pub seq: usize,
    pub text: String,
    pub metadata: Option<Value>,
}

impl ResponseEntry {
    pub fn word_count(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

/// Sliding window of the last N LLM responses.
#[derive(Debug)]
pub struct ResponseWindow {
    capacity: usize,
    entries: VecDeque<ResponseEntry>,
    seq_counter: usize,
}

impl ResponseWindow {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, entries: VecDeque::new(), seq_counter: 0 }
    }

    pub fn push(&mut self, text: impl Into<String>) {
        self.push_with_meta(text, None);
    }

    pub fn push_with_meta(&mut self, text: impl Into<String>, meta: Option<Value>) {
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(ResponseEntry {
            seq: self.seq_counter,
            text: text.into(),
            metadata: meta,
        });
        self.seq_counter += 1;
    }

    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn capacity(&self) -> usize { self.capacity }

    pub fn latest(&self) -> Option<&str> {
        self.entries.back().map(|e| e.text.as_str())
    }

    pub fn oldest(&self) -> Option<&str> {
        self.entries.front().map(|e| e.text.as_str())
    }

    pub fn all(&self) -> impl Iterator<Item = &ResponseEntry> {
        self.entries.iter()
    }

    pub fn texts(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.text.as_str()).collect()
    }

    pub fn is_full(&self) -> bool { self.entries.len() == self.capacity }

    /// True if the two most recent responses are identical.
    pub fn last_two_identical(&self) -> bool {
        if self.entries.len() < 2 { return false; }
        let n = self.entries.len();
        self.entries[n - 1].text == self.entries[n - 2].text
    }

    /// Average word count of responses in the window.
    pub fn avg_word_count(&self) -> f64 {
        if self.entries.is_empty() { return 0.0; }
        let total: usize = self.entries.iter().map(|e| e.word_count()).sum();
        total as f64 / self.entries.len() as f64
    }

    pub fn clear(&mut self) { self.entries.clear(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn push_and_len() {
        let mut w = ResponseWindow::new(3);
        w.push("a");
        w.push("b");
        assert_eq!(w.len(), 2);
    }

    #[test]
    fn evicts_oldest_when_full() {
        let mut w = ResponseWindow::new(2);
        w.push("first");
        w.push("second");
        w.push("third");
        assert_eq!(w.len(), 2);
        assert_eq!(w.oldest(), Some("second"));
    }

    #[test]
    fn latest_returns_most_recent() {
        let mut w = ResponseWindow::new(5);
        w.push("x");
        w.push("y");
        assert_eq!(w.latest(), Some("y"));
    }

    #[test]
    fn oldest_returns_earliest_in_window() {
        let mut w = ResponseWindow::new(3);
        w.push("a");
        w.push("b");
        assert_eq!(w.oldest(), Some("a"));
    }

    #[test]
    fn is_full() {
        let mut w = ResponseWindow::new(2);
        assert!(!w.is_full());
        w.push("a");
        w.push("b");
        assert!(w.is_full());
    }

    #[test]
    fn texts_vec() {
        let mut w = ResponseWindow::new(3);
        w.push("one");
        w.push("two");
        assert_eq!(w.texts(), vec!["one", "two"]);
    }

    #[test]
    fn last_two_identical_true() {
        let mut w = ResponseWindow::new(3);
        w.push("same");
        w.push("same");
        assert!(w.last_two_identical());
    }

    #[test]
    fn last_two_identical_false() {
        let mut w = ResponseWindow::new(3);
        w.push("a");
        w.push("b");
        assert!(!w.last_two_identical());
    }

    #[test]
    fn avg_word_count() {
        let mut w = ResponseWindow::new(3);
        w.push("one two three"); // 3 words
        w.push("one two");       // 2 words
        assert!((w.avg_word_count() - 2.5).abs() < 0.01);
    }

    #[test]
    fn avg_word_count_empty() {
        let w = ResponseWindow::new(3);
        assert_eq!(w.avg_word_count(), 0.0);
    }

    #[test]
    fn push_with_meta() {
        let mut w = ResponseWindow::new(3);
        w.push_with_meta("hello", Some(json!({"model": "claude-opus-4-7"})));
        assert!(w.all().next().unwrap().metadata.is_some());
    }

    #[test]
    fn clear_resets() {
        let mut w = ResponseWindow::new(3);
        w.push("x");
        w.clear();
        assert!(w.is_empty());
    }

    #[test]
    fn seq_numbers_increment() {
        let mut w = ResponseWindow::new(5);
        w.push("a");
        w.push("b");
        let seqs: Vec<usize> = w.all().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![0, 1]);
    }
}
