//! Port of `shamwari/gateway/src/plugin-skills.ts`: the skills that come with a
//! built-in plugin (Mzizi's today), added to a question that fits one.
//!
//! Nobody turns them on. The plugins Worker (`shamwari-plugins`) holds the
//! text, copied at a pinned version, and decides which skill fits; this
//! carries the last question there, and the one before it, and brings back at
//! most one skill. Nothing about the person goes with it.
//!
//! RULE 1. Call this only for a question that a cloud provider may see: the
//! chat endpoint calls it after its personal-scope branch has returned. As a
//! second check, a question the personal rules flag is not sent from here
//! either.
//!
//! An answer never depends on it: when the plugins Worker is missing, slow or
//! failing, the question is answered without the skill.

use crate::lang::js;
use crate::mcp::PLUGINS_BINDING;
use crate::modules::from_module;
use crate::personal::needs_own_information;
use crate::platform::Platform;
use crate::skills::AppliedSkill;
use crate::types::{Message, Role};
use serde_json::{json, Value};
use std::cell::Cell;

pub const PLUGIN_SKILLS_TIMEOUT_MS: u32 = 400;
pub const PLUGIN_SKILLS_COOLDOWN_MS: u64 = 30_000;
/// The same limit the plugins Worker sets: a longer text is pasted work.
pub const PLUGIN_SKILLS_MAX_QUESTION: usize = 2_000;
pub const PLUGIN_SKILLS_MAX: usize = 1;
/// The largest bundled skill is about 62,000 characters. Anything far past
/// that is not one of ours.
pub const PLUGIN_SKILL_BODY_MAX: usize = 100_000;

/// These skills were written for an assistant that can run commands and call
/// the plugin's tools. Chat cannot, and must not say that it did.
pub const NO_TOOLS_NOTE: &str = "This guidance was written for an assistant that can run commands and call tools. In this chat you cannot: explain, and show the command or code the person can run themselves. Never say that you ran, checked or fetched anything.";

thread_local! {
    /// The TypeScript module's `downUntil`: one isolate, one thread.
    static DOWN_UNTIL: Cell<u64> = const { Cell::new(0) };
}

/// For tests: close the breaker.
pub fn reset_plugin_skills_breaker() {
    DOWN_UNTIL.with(|d| d.set(0));
}

/// A question that may be sent: not pasted work, and not one the personal
/// rules flag.
fn may_be_sent(question: &str) -> bool {
    js::len(question) <= PLUGIN_SKILLS_MAX_QUESTION && !needs_own_information(question)
}

/// What the plugins Worker is asked: the last question, and the one before it
/// for a short follow-up. `None` when the last one may not be sent.
pub(crate) fn plugin_question(messages: &[Message]) -> Option<Value> {
    let mut asked = messages
        .iter()
        .rev()
        .filter(|m| m.role == Role::User)
        .map(|m| m.content.as_str());
    let question = asked
        .next()
        .filter(|q| !js::trim(q).is_empty() && may_be_sent(q))?;
    let mut ask = json!({ "question": question });
    if let Some(previous) = asked.next().filter(|q| !q.is_empty() && may_be_sent(q)) {
        ask["previous"] = previous.into();
    }
    Some(ask)
}

/// The body of the plugins Worker's answer, or `None` when it gave none.
pub(crate) async fn ask_plugins<P: Platform>(
    p: &P,
    method: &str,
    question: Value,
    timeout_ms: u32,
) -> Option<Value> {
    from_module(
        p,
        "plugins",
        PLUGINS_BINDING,
        method,
        &[question],
        timeout_ms,
    )
    .await
    .filter(|got| got["status"].as_f64() == Some(200.0))
    .map(|mut got| got["body"].take())
}

/// A field that holds words, as it came.
pub(crate) fn text<'a>(from: &'a Value, field: &str) -> Option<&'a str> {
    from[field].as_str().filter(|s| !js::trim(s).is_empty())
}

fn applied(skill: &Value) -> Option<AppliedSkill> {
    let name = text(skill, "name")?;
    let description = text(skill, "description")?;
    let instructions =
        text(skill, "instructions").filter(|s| js::len(s) <= PLUGIN_SKILL_BODY_MAX)?;
    Some(AppliedSkill {
        name: text(skill, "label").unwrap_or(name).to_owned(),
        description: description.to_owned(),
        instructions: format!("{NO_TOOLS_NOTE}\n\n{instructions}"),
    })
}

/// The built-in skill that fits the last question, if any. Never fails.
pub async fn ask_plugin_skills<P: Platform>(p: &P, messages: &[Message]) -> Vec<AppliedSkill> {
    if p.now_ms() < DOWN_UNTIL.with(Cell::get) {
        return Vec::new();
    }
    let Some(question) = plugin_question(messages) else {
        return Vec::new();
    };
    let Some(body) = ask_plugins(p, "guidance", question, PLUGIN_SKILLS_TIMEOUT_MS).await else {
        DOWN_UNTIL.with(|d| d.set(p.now_ms() + PLUGIN_SKILLS_COOLDOWN_MS));
        return Vec::new();
    };
    let skills = body["skills"].as_array().map_or(&[][..], Vec::as_slice);
    skills
        .iter()
        .filter_map(applied)
        .take(PLUGIN_SKILLS_MAX)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skills::with_skills;
    use crate::testing::{block_on, FakePlatform};

    fn skill() -> Value {
        json!({ "plugin": "mzizi", "name": "mzizi-design", "label": "Mzizi design", "description": "Use for Mzizi design.", "instructions": "# Mzizi design\nBody text is 17px." })
    }

    fn with(k: &str, v: Value) -> Value {
        let mut s = skill();
        s[k] = v;
        s
    }

    fn user(texts: &[&str]) -> Vec<Message> {
        texts.iter().map(|t| Message::new(Role::User, *t)).collect()
    }

    /// A plugins Worker that gives this answer.
    fn plugins(answer: Result<Value, String>) -> FakePlatform {
        reset_plugin_skills_breaker();
        let p = FakePlatform::new();
        p.on_call(move |name, _| (name == "PLUGINS.guidance").then(|| answer.clone()));
        p
    }

    fn found(skills: Value) -> FakePlatform {
        plugins(Ok(
            json!({ "status": 200, "body": { "version": "0.36.0", "skills": skills } }),
        ))
    }

    fn asks(p: &FakePlatform) -> Vec<Value> {
        p.calls.borrow().iter().map(|(_, a)| a[0].clone()).collect()
    }

    fn ask(p: &FakePlatform, messages: &[Message]) -> Vec<AppliedSkill> {
        block_on(ask_plugin_skills(p, messages))
    }

    #[test]
    fn sends_the_last_question_and_the_one_before_it_and_nothing_else() {
        let p = found(json!([skill()]));
        let messages = [
            Message::new(Role::User, "What is the smallest touch target in Mzizi?"),
            Message::new(Role::Assistant, "45px."),
            Message::new(Role::User, "And on a desktop?"),
        ];
        ask(&p, &messages);
        assert_eq!(
            asks(&p),
            [
                json!({ "question": "And on a desktop?", "previous": "What is the smallest touch target in Mzizi?" })
            ]
        );
    }

    #[test]
    fn gives_the_skill_under_the_name_people_read_and_says_first_that_chat_has_no_tools() {
        let got = ask(
            &found(json!([skill()])),
            &user(&["What are the Mzizi design tokens?"]),
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].name, "Mzizi design");
        assert_eq!(
            got[0].instructions,
            format!("{NO_TOOLS_NOTE}\n\n# Mzizi design\nBody text is 17px.")
        );
        let prompt = with_skills("BASE", &got);
        assert!(prompt.starts_with("BASE\n\n--- SKILLS TURNED ON"));
        assert!(prompt.contains("Body text is 17px."));
        // No label to read: its own name.
        let got = ask(
            &found(json!([with("label", json!(" "))])),
            &user(&["mzizi"]),
        );
        assert_eq!(got[0].name, "mzizi-design");
    }

    #[test]
    fn never_sends_a_question_the_personal_rules_flag_or_one_before_it_that_they_flag() {
        let p = found(json!([skill()]));
        assert!(ask(&p, &user(&["What is my payslip total in the Mzizi app?"])).is_empty());
        assert!(asks(&p).is_empty());
        ask(
            &p,
            &user(&[
                "What did my doctor say about my diagnosis?",
                "And in Mzizi?",
            ]),
        );
        assert_eq!(asks(&p), [json!({ "question": "And in Mzizi?" })]);
    }

    #[test]
    fn sends_nothing_for_pasted_work_or_an_empty_question() {
        let p = found(json!([skill()]));
        let long = "x".repeat(PLUGIN_SKILLS_MAX_QUESTION + 1);
        for messages in [user(&[&long]), user(&["mzizi", " \n"]), vec![]] {
            assert!(ask(&p, &messages).is_empty());
        }
        assert!(asks(&p).is_empty());
        // The limit counts UTF-16 units, as the plugins Worker does.
        ask(&p, &user(&[&"\u{1F600}".repeat(1_001)]));
        assert!(asks(&p).is_empty());
        ask(&p, &user(&[&"\u{1F600}".repeat(1_000)]));
        assert_eq!(asks(&p).len(), 1);
    }

    #[test]
    fn takes_one_skill_at_most_and_drops_anything_that_is_not_a_skill_of_ours() {
        let two = found(json!([skill(), with("name", json!("mzizi-roots"))]));
        assert_eq!(ask(&two, &user(&["mzizi"])).len(), 1);
        for bad in [
            with("instructions", json!("")),
            with("instructions", json!("x".repeat(PLUGIN_SKILL_BODY_MAX + 1))),
            with("description", json!(7)),
            json!(null),
            json!("mzizi"),
        ] {
            assert!(ask(&found(json!([bad])), &user(&["mzizi"])).is_empty());
        }
        let nothing = plugins(Ok(json!({ "status": 200, "body": {} })));
        assert!(ask(&nothing, &user(&["mzizi"])).is_empty());
        // An answer that names no skill is an answer: it is asked again.
        ask(&nothing, &user(&["mzizi"]));
        assert_eq!(asks(&nothing).len(), 2);
    }

    #[test]
    fn answers_without_the_skill_when_the_worker_fails_or_refuses_then_leaves_it_alone() {
        for answer in [
            Err("down".to_owned()),
            Err("timeout".to_owned()),
            Ok(json!({ "status": 403, "body": { "error": "caller_not_allowed" } })),
            Ok(Value::Null),
        ] {
            let p = plugins(answer);
            assert!(ask(&p, &user(&["mzizi"])).is_empty());
            assert!(ask(&p, &user(&["mzizi"])).is_empty());
            assert_eq!(asks(&p).len(), 1);
            *p.now.borrow_mut() += PLUGIN_SKILLS_COOLDOWN_MS;
            ask(&p, &user(&["mzizi"]));
            assert_eq!(asks(&p).len(), 2);
        }
    }
}
