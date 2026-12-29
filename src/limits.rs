//! Port of `shamwari/gateway/src/limits.ts`: how much of a conversation
//! travels (#420).
//!
//! The web and mobile chats send a short window already. An API caller can
//! send a thread of any length, which overflows the model and the embedding
//! model. The oldest turns are dropped first, the latest question is always
//! kept, and a latest question that is itself too large is refused rather
//! than cut: cutting it would answer a different question.
//!
//! Lengths are counted as JavaScript counts them, in UTF-16 units.

use crate::lang::js;
use crate::types::{Message, Role};

/// At most this many messages go to Ground and the model, the latest question
/// included.
pub const MAX_MESSAGES: usize = 24;

/// The combined length of the messages that are kept.
pub const MAX_HISTORY_CHARS: usize = 24_000;

/// A latest question longer than this is refused with 413.
pub const MAX_MESSAGE_CHARS: usize = 8_000;

/// How much of a question the embedding model is sent. A longer one adds time
/// and does not help the search; Core still gets the whole question.
pub const MAX_EMBEDDING_CHARS: usize = 2_000;

/// How much of a chat is sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub messages: usize,
    pub chars: usize,
}

/// The latest question is longer than [`MAX_MESSAGE_CHARS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MessageTooLarge;

/// Keeps the system messages and the latest question, and drops the oldest
/// other turns until the rest fits the short window, which is everyone's
/// (`memory.rs` has the long one). System messages come first in the result.
pub fn bound_messages(messages: &[Message]) -> Result<Vec<Message>, MessageTooLarge> {
    let short = Window {
        messages: MAX_MESSAGES,
        chars: MAX_HISTORY_CHARS,
    };
    bound_messages_to(messages, short)
}

/// [`bound_messages`], for another window.
pub fn bound_messages_to(
    messages: &[Message],
    max: Window,
) -> Result<Vec<Message>, MessageTooLarge> {
    let latest_question = messages.iter().rposition(|m| m.role == Role::User);
    if latest_question.is_some_and(|i| js::len(&messages[i].content) > MAX_MESSAGE_CHARS) {
        return Err(MessageTooLarge);
    }
    let (systems, mut kept): (Vec<usize>, Vec<usize>) =
        (0..messages.len()).partition(|&i| messages[i].role == Role::System);
    let latest = latest_question.or(kept.last().copied());

    let len = |i: &usize| js::len(&messages[*i].content);
    let mut chars: usize = systems.iter().chain(&kept).map(len).sum();
    while kept.len() > 1 && (systems.len() + kept.len() > max.messages || chars > max.chars) {
        let Some(oldest) = kept.iter().position(|&i| Some(i) != latest) else {
            break;
        };
        chars -= len(&kept.remove(oldest));
        // An answer with no question in front of it is not useful context.
        if kept
            .first()
            .is_some_and(|&i| messages[i].role == Role::Assistant && Some(i) != latest)
        {
            chars -= len(&kept.remove(0));
        }
    }
    Ok(systems
        .into_iter()
        .chain(kept)
        .map(|i| messages[i].clone())
        .collect())
}

/// What of `text` the embedding model is sent.
pub fn cap_embedding_text(text: &str) -> String {
    js::slice(text, MAX_EMBEDDING_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(t: impl Into<String>) -> Message {
        Message::new(Role::User, t)
    }
    fn assistant(t: impl Into<String>) -> Message {
        Message::new(Role::Assistant, t)
    }
    fn thread(turns: usize, text: impl Fn(usize) -> String) -> Vec<Message> {
        (0..turns)
            .flat_map(|i| [user(text(i)), assistant(text(i))])
            .collect()
    }

    #[test]
    fn a_short_thread_is_unchanged() {
        let m = vec![user("hello"), assistant("hi"), user("VAT rate?")];
        assert_eq!(bound_messages(&m), Ok(m));
    }

    #[test]
    fn the_oldest_turns_go_first_and_the_latest_question_and_the_system_prompt_stay() {
        let mut m = vec![Message::new(Role::System, "stay brief")];
        m.extend(thread(20, |i| format!("q{i}")));
        m.push(user("latest question"));
        let out = bound_messages(&m).unwrap();
        assert!(out.len() <= MAX_MESSAGES);
        assert_eq!(out[0], m[0]);
        assert_eq!(out[1].role, Role::User, "never opens on a lone answer");
        assert_eq!(out.last(), m.last());
        assert!(out.iter().all(|m| m.content != "q0"));
    }

    #[test]
    fn the_length_counts_as_well_as_the_number() {
        let mut m = thread(12, |_| "x".repeat(3_000));
        m.push(user("latest"));
        let out = bound_messages(&m).unwrap();
        assert!(out.iter().map(|m| js::len(&m.content)).sum::<usize>() <= MAX_HISTORY_CHARS);
        assert_eq!(out.last(), m.last());
    }

    #[test]
    fn a_latest_question_that_is_too_large_is_refused_an_older_one_is_dropped() {
        let long = "\u{1F600}".repeat(MAX_MESSAGE_CHARS / 2);
        assert!(bound_messages(&[user(long.clone())]).is_ok());
        assert_eq!(bound_messages(&[user(long + "y")]), Err(MessageTooLarge));
        let old = vec![user("y".repeat(MAX_HISTORY_CHARS)), user("ok")];
        assert_eq!(bound_messages(&old), Ok(vec![user("ok")]));
    }

    #[test]
    fn a_question_is_cut_for_the_embedding_model_only() {
        assert_eq!(cap_embedding_text("short"), "short");
        let long = "z".repeat(MAX_EMBEDDING_CHARS + 50);
        assert_eq!(cap_embedding_text(&long).len(), MAX_EMBEDDING_CHARS);
    }
}
