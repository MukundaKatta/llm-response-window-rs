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

use serde_json::Value;
use std::collections::VecDeque;

/// A single response stored in a [`ResponseWindow`].
///
/// Each entry carries a monotonically increasing sequence number, the response
/// text, and optional structured metadata (for example the model name or token
/// usage as arbitrary JSON).
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseEntry {
    /// Monotonic sequence number assigned when the entry was pushed.
    ///
    /// Sequence numbers are never reused for the lifetime of a window and keep
    /// increasing even after older entries are evicted, so they can be used to
    /// detect how many responses have flowed through the window in total.
    pub seq: usize,
    /// The response text.
    pub text: String,
    /// Optional structured metadata attached to the response.
    pub metadata: Option<Value>,
}

impl ResponseEntry {
    /// Returns the number of whitespace-separated words in the response text.
    ///
    /// ```
    /// use llm_response_window::ResponseEntry;
    /// let e = ResponseEntry { seq: 0, text: "one two three".into(), metadata: None };
    /// assert_eq!(e.word_count(), 3);
    /// ```
    pub fn word_count(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

/// Sliding window of the last `N` LLM responses.
///
/// The window keeps at most [`capacity`](ResponseWindow::capacity) entries.
/// Pushing a new response when the window is full evicts the oldest one, so the
/// window always reflects the most recent slice of a conversation.
///
/// A capacity of `0` produces a window that never stores anything: every push
/// is accepted (and still advances the sequence counter) but immediately
/// discarded, so [`len`](ResponseWindow::len) stays `0`.
#[derive(Debug, Clone)]
pub struct ResponseWindow {
    capacity: usize,
    entries: VecDeque<ResponseEntry>,
    seq_counter: usize,
}

impl ResponseWindow {
    /// Creates a new, empty window that retains at most `capacity` responses.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::with_capacity(capacity),
            seq_counter: 0,
        }
    }

    /// Pushes a response with no metadata.
    ///
    /// Equivalent to [`push_with_meta(text, None)`](ResponseWindow::push_with_meta).
    pub fn push(&mut self, text: impl Into<String>) {
        self.push_with_meta(text, None);
    }

    /// Pushes a response together with optional structured metadata.
    ///
    /// If the window is already at capacity, the oldest entry is evicted first.
    /// The sequence counter advances on every push, even when the window has a
    /// capacity of `0` and the entry is therefore not retained.
    ///
    /// ```
    /// use llm_response_window::ResponseWindow;
    /// use serde_json::json;
    ///
    /// let mut w = ResponseWindow::new(2);
    /// w.push_with_meta("hi", Some(json!({"model": "demo"})));
    /// assert_eq!(w.len(), 1);
    /// ```
    pub fn push_with_meta(&mut self, text: impl Into<String>, meta: Option<Value>) {
        let entry = ResponseEntry {
            seq: self.seq_counter,
            text: text.into(),
            metadata: meta,
        };
        self.seq_counter += 1;

        // A zero-capacity window retains nothing; we still advance `seq_counter`
        // above so callers can observe how many responses have been pushed.
        if self.capacity == 0 {
            return;
        }
        // Evict from the front until there is room. `>=` (rather than `==`)
        // keeps the invariant even if `capacity` were ever shrunk below the
        // current length.
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    /// Number of responses currently stored in the window.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the window currently holds no responses.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Maximum number of responses the window will retain.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Total number of responses ever pushed, including evicted ones.
    ///
    /// This equals the sequence number that will be assigned to the next push.
    pub fn total_pushed(&self) -> usize {
        self.seq_counter
    }

    /// The text of the most recently pushed response still in the window.
    pub fn latest(&self) -> Option<&str> {
        self.entries.back().map(|e| e.text.as_str())
    }

    /// The text of the oldest response still in the window.
    pub fn oldest(&self) -> Option<&str> {
        self.entries.front().map(|e| e.text.as_str())
    }

    /// The most recent entry (text and metadata), if any.
    pub fn latest_entry(&self) -> Option<&ResponseEntry> {
        self.entries.back()
    }

    /// Iterates over the entries from oldest to newest.
    pub fn all(&self) -> impl Iterator<Item = &ResponseEntry> {
        self.entries.iter()
    }

    /// Collects the response texts from oldest to newest.
    pub fn texts(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.text.as_str()).collect()
    }

    /// Returns `true` if the window holds its maximum number of responses.
    ///
    /// A zero-capacity window is considered full immediately, since it can never
    /// grow.
    pub fn is_full(&self) -> bool {
        self.entries.len() >= self.capacity
    }

    /// True if the two most recent responses are identical.
    ///
    /// Returns `false` if fewer than two responses are stored.
    pub fn last_two_identical(&self) -> bool {
        if self.entries.len() < 2 {
            return false;
        }
        let n = self.entries.len();
        self.entries[n - 1].text == self.entries[n - 2].text
    }

    /// Number of distinct response texts currently in the window.
    ///
    /// Useful as a cheap repetition signal: a value well below
    /// [`len`](ResponseWindow::len) means the model is repeating itself.
    pub fn distinct_count(&self) -> usize {
        let mut seen: Vec<&str> = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            if !seen.contains(&e.text.as_str()) {
                seen.push(e.text.as_str());
            }
        }
        seen.len()
    }

    /// Average word count of responses in the window.
    ///
    /// Returns `0.0` when the window is empty.
    pub fn avg_word_count(&self) -> f64 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let total: usize = self.entries.iter().map(|e| e.word_count()).sum();
        total as f64 / self.entries.len() as f64
    }

    /// Removes all entries from the window.
    ///
    /// The sequence counter is preserved, so sequence numbers continue to
    /// increase after a clear.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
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
        w.push("one two"); // 2 words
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

    #[test]
    fn seq_numbers_keep_increasing_after_eviction() {
        let mut w = ResponseWindow::new(2);
        w.push("a"); // seq 0
        w.push("b"); // seq 1
        w.push("c"); // seq 2, evicts "a"
        let seqs: Vec<usize> = w.all().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![1, 2]);
    }

    #[test]
    fn zero_capacity_never_stores() {
        // Regression test: previously a capacity-0 window grew without bound
        // because `len == capacity` was `0 == 0` while `pop_front` on an empty
        // deque did nothing, so every `push_back` was retained.
        let mut w = ResponseWindow::new(0);
        w.push("a");
        w.push("b");
        assert_eq!(w.len(), 0);
        assert!(w.is_empty());
        assert!(w.is_full());
        assert_eq!(w.latest(), None);
        assert_eq!(w.oldest(), None);
        // The sequence counter still advances so total throughput is observable.
        assert_eq!(w.total_pushed(), 2);
    }

    #[test]
    fn capacity_one_keeps_only_latest() {
        let mut w = ResponseWindow::new(1);
        w.push("a");
        w.push("b");
        w.push("c");
        assert_eq!(w.len(), 1);
        assert_eq!(w.latest(), Some("c"));
        assert_eq!(w.oldest(), Some("c"));
    }

    #[test]
    fn capacity_accessor() {
        let w = ResponseWindow::new(7);
        assert_eq!(w.capacity(), 7);
    }

    #[test]
    fn total_pushed_counts_all_including_evicted() {
        let mut w = ResponseWindow::new(2);
        for s in ["a", "b", "c", "d"] {
            w.push(s);
        }
        assert_eq!(w.len(), 2);
        assert_eq!(w.total_pushed(), 4);
    }

    #[test]
    fn clear_preserves_seq_counter() {
        let mut w = ResponseWindow::new(3);
        w.push("a");
        w.push("b");
        w.clear();
        w.push("c");
        // After clearing, the new entry continues the sequence rather than
        // restarting at 0.
        assert_eq!(w.latest_entry().unwrap().seq, 2);
        assert_eq!(w.total_pushed(), 3);
    }

    #[test]
    fn latest_entry_returns_full_entry() {
        let mut w = ResponseWindow::new(3);
        assert!(w.latest_entry().is_none());
        w.push_with_meta("hi", Some(json!({"k": "v"})));
        let e = w.latest_entry().unwrap();
        assert_eq!(e.text, "hi");
        assert_eq!(e.metadata, Some(json!({"k": "v"})));
    }

    #[test]
    fn distinct_count_detects_repetition() {
        let mut w = ResponseWindow::new(4);
        w.push("hello");
        w.push("hello");
        w.push("world");
        assert_eq!(w.len(), 3);
        assert_eq!(w.distinct_count(), 2);
    }

    #[test]
    fn distinct_count_all_unique() {
        let mut w = ResponseWindow::new(3);
        w.push("a");
        w.push("b");
        w.push("c");
        assert_eq!(w.distinct_count(), 3);
    }

    #[test]
    fn distinct_count_empty() {
        let w = ResponseWindow::new(3);
        assert_eq!(w.distinct_count(), 0);
    }

    #[test]
    fn entry_word_count() {
        let e = ResponseEntry {
            seq: 0,
            text: "the quick brown fox".into(),
            metadata: None,
        };
        assert_eq!(e.word_count(), 4);
    }

    #[test]
    fn clone_is_independent() {
        let mut w = ResponseWindow::new(3);
        w.push("a");
        let mut clone = w.clone();
        clone.push("b");
        assert_eq!(w.len(), 1);
        assert_eq!(clone.len(), 2);
    }
}
