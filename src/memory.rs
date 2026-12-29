//! Port of `shamwari/gateway/src/memory.ts`: how much of a chat goes back to
//! the model with each question.
//!
//! Everyone gets the short window (`limits.rs`). A plan named in
//! `data/usage-limits.json` gets the whole chat, up to 400,000 tokens; past
//! that the device asks for a summary (`summarise: true`) and sends it in
//! place of the older part. The chat and its summary stay on the person's
//! device: the gateway keeps neither.

use crate::allowance::LIMITS;
use crate::auth::sha256_hex;
use crate::limits::Window;
use crate::plan::Plan;
use crate::types::{Message, Role};

/// Characters to a token when deciding how much fits. English is nearer four
/// and Shona and Ndebele nearer three, so the lower figure keeps every
/// language under the ceiling.
const CHARS_PER_TOKEN: usize = 3;

fn most_tokens() -> usize {
    LIMITS["memory"]["tokens"]
        .as_u64()
        .expect("the memory has an amount") as usize
}

/// The most a long chat may send, or less for a model that can read less than
/// that (`context_tokens`). Room is left for the sources and the answer.
pub fn long_window(context_tokens: Option<usize>) -> Window {
    let tokens = context_tokens.map_or(usize::MAX, |t| t.saturating_sub(40_000));
    Window {
        messages: usize::MAX,
        chars: tokens.min(most_tokens()) * CHARS_PER_TOKEN,
    }
}

/// What a device is told to stay under, in characters: room is left for the
/// sources, the question and the answer.
pub fn device_chars(context_tokens: Option<usize>) -> usize {
    long_window(context_tokens).chars * 9 / 10
}

/// Not known is no: unlike a limit, this gives something extra, and an unknown
/// plan has not bought it.
pub fn remembers_whole_chat(plan: Option<Plan>) -> bool {
    plan.is_some_and(|plan| {
        LIMITS["memory"]["plans"]
            .as_array()
            .is_some_and(|plans| plans.iter().any(|p| p == plan.as_str()))
    })
}

/// The prompt for a long chat, in the order that keeps it affordable. A
/// provider charges about a fifth for the start of a prompt it has just seen,
/// so what does not change comes first (instructions, then the chat so far)
/// and what does comes last (this question's sources, then the question).
pub fn long_prompt(instructions: String, history: Vec<Message>, sources: &str) -> Vec<Message> {
    let question = history.iter().rposition(|m| m.role == Role::User);
    let mut prompt = history;
    if !sources.is_empty() {
        let at = question.unwrap_or(prompt.len());
        prompt.insert(at, Message::new(Role::System, sources));
    }
    prompt.insert(0, Message::new(Role::System, instructions));
    prompt
}

/// Asked at the end of a chat that has grown too long. The answer takes the
/// place of what it covers.
pub const SUMMARY_REQUEST: &str =
    "This chat has grown long. Write a summary that can take the place of everything above, so that we can carry on \
     without it. Keep: what I asked for and why, what I told you, what was decided, names, numbers and dates exactly \
     as given, the sources that mattered, and anything still open. Leave out greetings and repetition. Write in the \
     language we have mostly used. Give only the summary.";

/// Sends one chat's questions to the same place, where the start of its prompt
/// is still held. A one-way hash of the person and how the chat began: it names
/// neither, and it is the same for the whole chat.
pub fn chat_affinity(owner_entity_id: &str, history: &[Message]) -> String {
    let first = history
        .iter()
        .find(|m| m.role == Role::User)
        .map_or("", |m| m.content.as_str());
    let mut hash = sha256_hex(&format!("{owner_entity_id}\n{first}"));
    hash.truncate(32);
    hash
}

#[cfg(test)]
mod tests {
    //! `test/memory.test.ts`.
    use super::*;
    use crate::limits::bound_messages_to;

    fn u(t: &str) -> Message {
        Message::new(Role::User, t)
    }
    fn a(t: &str) -> Message {
        Message::new(Role::Assistant, t)
    }
    fn texts(m: &[Message]) -> Vec<&str> {
        m.iter().map(|m| m.content.as_str()).collect()
    }

    #[test]
    fn is_for_plus_and_pro_and_not_for_a_plan_that_is_not_known() {
        let remembered =
            [Some(Plan::Free), Some(Plan::Plus), Some(Plan::Pro), None].map(remembers_whole_chat);
        assert_eq!(remembered, [false, true, true, false]);
    }

    #[test]
    fn is_at_most_400_000_tokens_with_the_device_told_to_stop_short_of_it() {
        assert_eq!(long_window(None).chars / 3, 400_000);
        assert_eq!(device_chars(None), 1_080_000);
    }

    #[test]
    fn a_model_that_reads_less_is_sent_less() {
        assert_eq!(long_window(Some(262_144)).chars, 222_144 * 3);
        assert_eq!(long_window(Some(1_048_576)), long_window(None));
        assert_eq!(long_window(Some(8_000)).chars, 0);
    }

    #[test]
    fn drops_the_oldest_turns_past_that_and_keeps_the_question() {
        let big = "x".repeat(500_000);
        let chat = [
            u("first"),
            a(&big),
            u("second"),
            a(&big),
            u("third"),
            a(&big),
            u("now"),
        ];
        let kept = bound_messages_to(&chat, long_window(None)).unwrap();
        assert_eq!(texts(&kept), ["second", &big, "third", &big, "now"]);
    }

    #[test]
    fn puts_what_changes_last_so_the_start_of_the_prompt_is_the_same_next_time() {
        let prompt = |history, sources| long_prompt("Be Shamwari.".into(), history, sources);
        let next = prompt(vec![u("one"), a("A1"), u("two")], "SOURCES 2");
        assert_eq!(
            texts(&next),
            ["Be Shamwari.", "one", "A1", "SOURCES 2", "two"]
        );
        assert_eq!(next[3].role, Role::System);
        assert_eq!(texts(&prompt(vec![u("one")], "")), ["Be Shamwari.", "one"]);
        assert_eq!(
            texts(&prompt(vec![a("A1")], "SOURCES")),
            ["Be Shamwari.", "A1", "SOURCES"]
        );
    }

    #[test]
    fn keeps_one_chat_together_without_naming_anyone() {
        let id = chat_affinity("person_a", &[u("one")]);
        assert_eq!(
            id,
            chat_affinity("person_a", &[u("one"), a("A1"), u("two")])
        );
        assert_ne!(id, chat_affinity("person_b", &[u("one")]));
        assert_eq!(id.len(), 32);
    }
}
