//! Port of `shamwari/gateway/src/live.ts`: live facts from our own services
//! (weather first), through the private Worker `shamwari-live`.
//!
//! That Worker decides whether a question is for one of the services and asks
//! it; this only carries the question there and the answer back. It gets the
//! last question and the one before it, and nothing else: no person's id,
//! sign-in, saved chat or earlier answers. `ground()` calls it only where a
//! cloud provider may see the question, so a personal question is never sent.
//!
//! An answer never depends on it: without the binding, or when it is slow or
//! failing, chat goes on as before.

use crate::auth::js_truthy;
use crate::config::Config;
use crate::lang::js;
use crate::modules::settled;
use crate::platform::{within, HttpRequest, Platform};
use crate::types::{GroundChunk, Message, Role};
use serde_json::{json, Value};
use std::cell::Cell;

pub const LIVE_BINDING: &str = "LIVE";
/// The Worker's own limit per service is 1.5 s, so its "could not be checked"
/// note still arrives in time.
pub const LIVE_TIMEOUT_MS: u32 = 1_800;
const COOLDOWN_MS: u64 = 30_000;
/// A longer text is pasted work, not a question for one of these services. It
/// is not sent.
pub const LIVE_MAX_QUESTION: usize = 300;
const MAX_ITEMS: usize = 6;
const MAX_CHARS: usize = 3_000;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveFacts {
    pub chunks: Vec<GroundChunk>,
    /// What the model must know when a service was needed and had no answer,
    /// such as "ask which town".
    pub notes: Vec<String>,
}

thread_local! {
    // Per isolate: after a failure it is left alone for a while.
    static DOWN_UNTIL: Cell<u64> = const { Cell::new(0) };
}

/// Forget the last failure (tests).
pub fn reset_live_breaker() {
    DOWN_UNTIL.set(0);
}

fn text(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
        .filter(|s| !js::trim(s).is_empty())
}

fn fact(item: &Value) -> Option<GroundChunk> {
    Some(GroundChunk {
        title: text(item.get("title"))?.to_owned(),
        content: js::slice(text(item.get("content"))?, MAX_CHARS),
        authority: text(item.get("authority"))?.to_owned(),
        heading: None,
        resource_type: "live data".into(),
        source_url: text(item.get("url"))
            .filter(|u| u.starts_with("https://"))
            .map(str::to_owned),
        effective_from: None,
        scope: "platform".into(),
    })
}

/// What our services say about the latest question. Never fails.
pub async fn ask_live<P: Platform>(p: &P, cfg: &Config, messages: &[Message]) -> LiveFacts {
    let none = LiveFacts::default();
    if !cfg.live_binding || p.now_ms() < DOWN_UNTIL.get() {
        return none;
    }
    let mut asked = messages
        .iter()
        .rev()
        .filter(|m| m.role == Role::User)
        .map(|m| m.content.as_str());
    let short = |q: &&str| js::len(q) <= LIVE_MAX_QUESTION;
    let Some(question) = asked
        .next()
        .filter(short)
        .filter(|q| !js::trim(q).is_empty())
    else {
        return none;
    };
    let mut body = json!({ "question": question });
    if let Some(previous) = asked.next().filter(short).filter(|q| !q.is_empty()) {
        body["previous"] = json!(previous);
    }
    let req = HttpRequest {
        method: "POST".into(),
        url: "https://shamwari-live/v1/live".into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        body: Some(body.to_string()),
        timeout_ms: Some(LIVE_TIMEOUT_MS),
    };
    let read = async {
        let res = p.fetch_service(LIVE_BINDING, req).await?;
        if !res.ok() {
            return Err(format!("http_{}", res.status));
        }
        serde_json::from_str::<Value>(&res.body).map_err(|e| e.to_string())
    };
    let got = within(p, LIVE_TIMEOUT_MS, "live", read).await;
    let Some(got) = settled("live", got).filter(js_truthy) else {
        DOWN_UNTIL.set(p.now_ms() + COOLDOWN_MS);
        return none;
    };
    let list = |k: &str| got.get(k).and_then(Value::as_array).into_iter().flatten();
    LiveFacts {
        chunks: list("items").filter_map(fact).take(MAX_ITEMS).collect(),
        notes: list("notes")
            .filter_map(|n| text(Some(n)))
            .take(MAX_ITEMS)
            .map(str::to_owned)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    //! `test/live.test.ts`: what is sent and what is used. What `ground()` does
    //! with it is tested there.
    use super::*;
    use crate::platform::HttpResponse;
    use crate::testing::{block_on, FakePlatform};

    fn world(reply: impl Fn() -> Result<HttpResponse, String> + 'static) -> FakePlatform {
        reset_live_breaker();
        let p = FakePlatform::new();
        p.on_fn(move |r| r.url.contains("shamwari-live").then(&reply));
        p
    }
    fn ok(body: Value) -> impl Fn() -> Result<HttpResponse, String> {
        move || {
            Ok(HttpResponse {
                status: 200,
                headers: vec![],
                body: body.to_string(),
            })
        }
    }
    fn user(texts: &[&str]) -> Vec<Message> {
        let m = |t: &&str| Message::new(Role::User, *t);
        texts.iter().map(m).collect()
    }
    fn ask(p: &FakePlatform, messages: &[Message]) -> LiveFacts {
        let cfg = Config {
            live_binding: true,
            ..Default::default()
        };
        block_on(ask_live(p, &cfg, messages))
    }
    fn weather() -> Value {
        json!({ "title": "Weather in Harare", "content": "Today: 17°C to 23°C.", "authority": "Mukoko Weather", "url": "https://weather.mukoko.com/harare" })
    }

    #[test]
    fn sends_the_last_two_questions_and_nothing_else() {
        let p = world(ok(json!({ "items": [weather()], "notes": [] })));
        let mut chat = user(&["first", "rain in Harare?"]);
        chat.push(Message::new(Role::Assistant, "An answer"));
        chat.extend(user(&["and tomorrow?"]));
        assert_eq!(ask(&p, &chat).chunks.len(), 1);
        let sent = p.requests.borrow();
        assert_eq!(
            sent[0].body.as_deref(),
            Some(r#"{"question":"and tomorrow?","previous":"rain in Harare?"}"#)
        );
        assert_eq!(sent[0].headers.len(), 1);
        assert_eq!(*p.services.borrow(), ["LIVE"]);
    }

    #[test]
    fn does_not_send_a_long_or_an_empty_text() {
        let p = world(ok(json!({ "items": [] })));
        let long = "x".repeat(LIVE_MAX_QUESTION + 1);
        for chat in [&[long.as_str()][..], &["  "], &[]] {
            assert_eq!(ask(&p, &user(chat)), LiveFacts::default());
        }
        assert!(p.requests.borrow().is_empty());
        ask(&p, &user(&[&long, "rain?"]));
        let sent = p.requests.borrow()[0].body.clone();
        assert_eq!(sent.as_deref(), Some(r#"{"question":"rain?"}"#));
    }

    #[test]
    fn adds_nothing_after_a_failure_then_leaves_it_alone_for_a_while() {
        let status = |status, body: &str| HttpResponse {
            status,
            headers: vec![],
            body: body.into(),
        };
        let replies: [Result<HttpResponse, String>; 4] = [
            Ok(status(503, "no")),
            Ok(status(200, "<html>")),
            Ok(status(200, "null")),
            Err("down".into()),
        ];
        for reply in replies {
            let p = world(move || reply.clone());
            for _ in 0..2 {
                assert_eq!(ask(&p, &user(&["rain?"])), LiveFacts::default());
            }
            assert_eq!(p.requests.borrow().len(), 1);
            *p.now.borrow_mut() += COOLDOWN_MS;
            ask(&p, &user(&["rain?"]));
            assert_eq!(p.requests.borrow().len(), 2);
        }
    }

    #[test]
    fn drops_items_it_cannot_use_and_links_that_are_not_https() {
        let mut bad_link = weather();
        bad_link["url"] = json!("javascript:alert(1)");
        let p = world(ok(
            json!({ "items": [null, {}, bad_link], "notes": [1, "", "Ask which town."] }),
        ));
        let got = ask(&p, &user(&["weather in Harare"]));
        assert_eq!(got.chunks.len(), 1);
        assert_eq!(got.chunks[0].source_url, None);
        assert_eq!(got.notes, ["Ask which town."]);
    }
}
