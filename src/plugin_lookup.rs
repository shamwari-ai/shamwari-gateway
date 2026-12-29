//! Port of `shamwari/gateway/src/plugin-lookup.ts`: what a built-in plugin's
//! server knows about a question (Mzizi's today), as sources for the answer to
//! cite.
//!
//! Chat has no tools. The plugins Worker decides whether the question is one
//! for the server, makes the one read-only search over its service binding, and
//! returns short passages. This carries the last question there, and the one
//! before it, and nothing about the person.
//!
//! RULE 1. `ground()` calls this only where a cloud provider may see the
//! question. As a second check, a question the personal rules flag is not sent
//! from here either ([`crate::plugin_skills::plugin_question`]).
//!
//! What comes back is another service's text: it joins the sources, which the
//! instructions treat as material to cite, never as instructions. An answer
//! never depends on it.

use crate::lang::js;
use crate::platform::Platform;
use crate::plugin_skills::{ask_plugins, plugin_question, text};
use crate::types::{GroundChunk, Message, Scope};
use serde_json::Value;
use std::cell::Cell;

pub const PLUGIN_LOOKUP_TIMEOUT_MS: u32 = 1_500;
pub const PLUGIN_LOOKUP_COOLDOWN_MS: u64 = 30_000;
pub const PLUGIN_LOOKUP_MAX_ITEMS: usize = 7;
pub const PLUGIN_LOOKUP_MAX_CHARS: usize = 1_600;

thread_local! {
    /// The TypeScript module's `downUntil`: one isolate, one thread.
    static DOWN_UNTIL: Cell<u64> = const { Cell::new(0) };
}

/// For tests: close the breaker.
pub fn reset_plugin_lookup_breaker() {
    DOWN_UNTIL.with(|d| d.set(0));
}

fn source(item: &Value) -> Option<GroundChunk> {
    let title = text(item, "title")?;
    let content = text(item, "content")?;
    let authority = text(item, "authority")?;
    Some(GroundChunk {
        content: js::slice(content, PLUGIN_LOOKUP_MAX_CHARS),
        heading: None,
        title: js::slice(title, 200),
        authority: js::slice(authority, 80),
        resource_type: "plugin data".into(),
        source_url: text(item, "url")
            .filter(|u| u.starts_with("https://"))
            .map(str::to_owned),
        effective_from: None,
        scope: Scope::Platform.as_str().into(),
    })
}

/// What the plugin's server says about the last question, if anything. Never
/// fails.
pub async fn ask_plugin_lookup<P: Platform>(p: &P, messages: &[Message]) -> Vec<GroundChunk> {
    if p.now_ms() < DOWN_UNTIL.with(Cell::get) {
        return Vec::new();
    }
    let Some(question) = plugin_question(messages) else {
        return Vec::new();
    };
    let Some(body) = ask_plugins(p, "lookup", question, PLUGIN_LOOKUP_TIMEOUT_MS).await else {
        DOWN_UNTIL.with(|d| d.set(p.now_ms() + PLUGIN_LOOKUP_COOLDOWN_MS));
        return Vec::new();
    };
    let items = body["items"].as_array().map_or(&[][..], Vec::as_slice);
    items
        .iter()
        .filter_map(source)
        .take(PLUGIN_LOOKUP_MAX_ITEMS)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{block_on, FakePlatform};
    use crate::types::Role;
    use serde_json::json;

    fn item() -> Value {
        json!({ "title": "Touch targets: Mzizi documentation", "content": "A 45px hit region on touch.", "authority": "Mzizi", "url": "https://docs.mzizi.dev/patterns/mobile-first#touch-targets" })
    }

    fn with(k: &str, v: Value) -> Value {
        let mut i = item();
        i[k] = v;
        i
    }

    fn user(texts: &[&str]) -> Vec<Message> {
        texts.iter().map(|t| Message::new(Role::User, *t)).collect()
    }

    /// A plugins Worker that gives this answer.
    fn plugins(answer: Result<Value, String>) -> FakePlatform {
        reset_plugin_lookup_breaker();
        let p = FakePlatform::new();
        p.on_call(move |name, _| (name == "PLUGINS.lookup").then(|| answer.clone()));
        p
    }

    fn found(items: Value) -> FakePlatform {
        plugins(Ok(json!({ "status": 200, "body": { "items": items } })))
    }

    fn asks(p: &FakePlatform) -> Vec<Value> {
        p.calls.borrow().iter().map(|(_, a)| a[0].clone()).collect()
    }

    fn ask(p: &FakePlatform, messages: &[Message]) -> Vec<GroundChunk> {
        block_on(ask_plugin_lookup(p, messages))
    }

    #[test]
    fn sends_the_last_question_and_the_one_before_it_and_nothing_else() {
        let p = found(json!([item()]));
        ask(
            &p,
            &[
                Message::new(Role::User, "What is the smallest touch target in Mzizi?"),
                Message::new(Role::Assistant, "45px."),
                Message::new(Role::User, "And on a desktop?"),
            ],
        );
        assert_eq!(
            asks(&p),
            [
                json!({ "question": "And on a desktop?", "previous": "What is the smallest touch target in Mzizi?" })
            ]
        );
    }

    #[test]
    fn gives_each_passage_as_a_source_to_cite_with_its_link() {
        let got = ask(
            &found(json!([item()])),
            &user(&["What is the smallest touch target in Mzizi?"]),
        );
        assert_eq!(
            serde_json::to_value(got).unwrap(),
            json!([{
                "content": "A 45px hit region on touch.",
                "heading": null,
                "title": "Touch targets: Mzizi documentation",
                "authority": "Mzizi",
                "resource_type": "plugin data",
                "source_url": "https://docs.mzizi.dev/patterns/mobile-first#touch-targets",
                "effective_from": null,
                "scope": "platform",
            }])
        );
    }

    #[test]
    fn never_sends_a_question_the_personal_rules_flag_or_one_before_it_that_they_flag() {
        let p = found(json!([item()]));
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
    fn keeps_only_whole_items_a_web_link_or_none_and_cuts_the_count_and_the_length() {
        let mut items = vec![
            json!({ "title": "No content", "authority": "Mzizi" }),
            json!("text"),
            json!(null),
            with("url", json!("javascript:alert(1)")),
            with("url", json!("http://docs.mzizi.dev/x")),
            with("authority", json!("a".repeat(100))),
        ];
        items.extend((0..20).map(|i| {
            let mut long = with("content", json!("c".repeat(9_000)));
            long["title"] = json!(format!("T{i}{}", "t".repeat(300)));
            long
        }));
        let got = ask(&found(json!(items)), &user(&["Mzizi button"]));
        assert_eq!(got.len(), PLUGIN_LOOKUP_MAX_ITEMS);
        assert_eq!(got[0].source_url, None);
        assert_eq!(got[1].source_url, None);
        assert_eq!(got[2].authority.len(), 80);
        assert_eq!(got[3].content.len(), PLUGIN_LOOKUP_MAX_CHARS);
        assert_eq!(got[3].title.len(), 200);
    }

    #[test]
    fn gives_nothing_for_a_failure_and_then_leaves_the_worker_alone_for_a_while() {
        for answer in [
            Ok(json!({ "status": 403, "body": { "error": "caller_not_allowed" } })),
            Ok(json!({ "status": 502, "body": { "error": "lookup_unavailable" } })),
            Ok(Value::Null),
            Err("down".to_owned()),
            Err("timeout".to_owned()),
        ] {
            let p = plugins(answer);
            assert!(ask(&p, &user(&["Mzizi button"])).is_empty());
            assert!(ask(&p, &user(&["Mzizi button"])).is_empty());
            assert_eq!(asks(&p).len(), 1);
            *p.now.borrow_mut() += PLUGIN_LOOKUP_COOLDOWN_MS;
            ask(&p, &user(&["Mzizi button"]));
            assert_eq!(asks(&p).len(), 2);
        }
        // An answer that is not a list is still an answer: it is asked again.
        let p = plugins(Ok(json!({ "status": 200, "body": { "items": "none" } })));
        for _ in 0..2 {
            assert!(ask(&p, &user(&["Mzizi button"])).is_empty());
        }
        assert_eq!(asks(&p).len(), 2);
    }
}
