//! A signed-in person's allowance through the gateway (`allowance.test.ts`,
//! "through the gateway"): counted, enforced, shown, kept apart from everybody
//! else's, and never a reason to stop somebody when it cannot be read.

use super::world::*;
use crate::allowance::{limit, Window};
use crate::http::{Req, Resp};
use crate::plan::{reset_plans, Plan, RECHECK_MS};
use crate::platform::StreamedResponse;
use crate::testing::block_on;
use crate::types::AuthContext;
use crate::workos::WORKOS_KEY_TYPE;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// A world where the caller is a signed-in person, and what the Servers API
/// says their plan is.
struct People {
    w: World,
    plan: Rc<RefCell<Value>>,
}

const HOURS: Window = Window::SevenHours;

fn person(id: &str) -> AuthContext {
    AuthContext {
        owner_entity_id: id.into(),
        key_type: WORKOS_KEY_TYPE.into(),
        ..auth()
    }
}

fn people(plan: Value) -> People {
    reset_plans();
    let mut cfg = env();
    cfg.person_usage_binding = true;
    let w = World::with(cfg);
    w.set_auth(caller_token(), &person("person_a"));
    w.set_auth(channel_key(), &person("person_b"));
    let plan = Rc::new(RefCell::new(plan));
    let said = plan.clone();
    w.p.fake.on_fn(move |r| {
        r.url.ends_with("/v1/events/me/plan").then(|| {
            Ok(crate::platform::HttpResponse {
                status: 200,
                headers: vec![],
                body: json!({ "plan": *said.borrow() }).to_string(),
            })
        })
    });
    let p = People { w, plan };
    p.uses(3_000, 1_000);
    p
}

impl People {
    /// What the next answers use.
    fn uses(&self, input: u64, output: u64) {
        self.w.settings().usage = json!({ "prompt_tokens": input, "completion_tokens": output });
    }
    fn ask(&self) -> Resp {
        self.w.chat(PLAIN_Q, json!({}))
    }
    fn ask_as(&self, key: &str) -> Resp {
        let bearer = format!("Bearer {key}");
        self.w
            .chat_with(PLAIN_Q, json!({}), &[("Authorization", &bearer)])
    }
    fn usage_as(&self, key: &str) -> Resp {
        self.w.send(Req {
            method: "GET".into(),
            url: "https://gw.example/v1/usage".into(),
            headers: vec![
                ("authorization".into(), format!("Bearer {key}")),
                ("origin".into(), SITE.into()),
            ],
            body: String::new(),
        })
    }
    fn usage(&self) -> Value {
        self.usage_as(caller_token()).body_json()
    }
    fn used(&self) -> u64 {
        self.usage()["windows"][0]["used"].as_u64().unwrap()
    }
}

#[test]
fn each_person_sees_their_own_use_and_core_is_never_asked_for_a_total() {
    let p = people(json!("free"));
    assert_eq!(p.ask().status, 200);
    let r = p.usage_as(caller_token());
    assert_eq!(r.header("cache-control"), Some("private, no-store"));
    assert_eq!(r.header("access-control-allow-origin"), Some(SITE));
    let a = r.body_json();
    assert_eq!(a["plan"], "free");
    for (i, w) in crate::allowance::WINDOWS.into_iter().enumerate() {
        assert_eq!(a["windows"][i]["window"], json!(w));
        assert_eq!(a["windows"][i]["used"], 4_000);
        assert_eq!(a["windows"][i]["limit"], limit(Plan::Free, w));
        assert!(a["windows"][i]["resets_at"].is_string());
    }
    assert_eq!(a["models"][0]["answers"], 1);
    assert_eq!(a["models"][0]["tokens"], 4_000);

    let b = p.usage_as(channel_key()).body_json();
    assert_eq!(b["windows"][2]["used"], 0);
    assert_eq!(b["windows"][0]["resets_at"], Value::Null);
    assert!(!p.w.requests().iter().any(|r| r.url.contains("rollup")));
}

#[test]
fn the_limit_stops_the_next_question_before_a_model_and_nobody_elses() {
    let p = people(json!("free"));
    p.uses(limit(Plan::Free, HOURS), 0);
    assert_eq!(p.ask().status, 200);
    let asked = p.w.completions().len();
    let r = p.ask();
    assert_eq!(r.status, 429);
    let b = r.body_json();
    assert_eq!(b["error"], "quota_exceeded");
    assert_eq!(b["plan"], "free");
    assert_eq!(b["window"], "seven_hours");
    assert!(b["resets_at"].is_string());
    assert_eq!(r.header("retry-after"), Some("25200"));
    assert_eq!(p.w.completions().len(), asked);
    assert_eq!(p.ask_as(channel_key()).status, 200);
}

#[test]
fn the_plan_is_read_again_before_somebody_is_stopped() {
    let p = people(json!("free"));
    p.uses(limit(Plan::Free, HOURS), 0);
    p.ask();
    *p.plan.borrow_mut() = json!("plus");
    *p.w.p.fake.now.borrow_mut() += RECHECK_MS;
    assert_eq!(p.ask().status, 200);
}

#[test]
fn nobody_is_stopped_while_their_plan_is_not_known_or_the_counter_is_down() {
    let p = people(json!("custom"));
    p.uses(limit(Plan::Free, Window::Month) * 2, 0);
    p.ask();
    assert_eq!(p.ask().status, 200);
    let u = p.usage();
    assert_eq!(u["plan"], Value::Null);
    assert_eq!(u["windows"][0]["limit"], limit(Plan::Free, HOURS));
    // Each limit is reported once, by plan and window and never by person.
    let points = p.w.p.fake.points.borrow().clone();
    let at_once = ["seven_hours", "week", "month"].map(|w| {
        let point = json!({ "indexes": [w], "blobs": ["unknown", w], "doubles": [1] });
        ("LIMITS".to_owned(), point)
    });
    assert_eq!(points, at_once);

    let p = people(json!("free"));
    p.w.p.fake.people_down.set(true);
    assert_eq!(p.ask().status, 200);
    let r = p.usage_as(caller_token());
    assert_eq!(r.status, 503);
    assert_eq!(r.body_json(), json!({ "error": "usage_unavailable" }));
}

#[test]
fn what_is_stored_is_counts_and_a_model_name() {
    let p = people(json!("free"));
    p.ask();
    let kept = p.w.p.fake.people.borrow()["person_a"]
        .state
        .borrow()
        .clone();
    let text = serde_json::to_string(&kept).unwrap();
    for leak in ["section", "generated", "person"] {
        assert!(!text.contains(leak), "{text}");
    }
}

#[test]
fn seen_input_counts_at_a_fifth_and_a_cited_passage_takes_nothing() {
    let p = people(json!("plus"));
    p.w.settings().usage = json!({
        "prompt_tokens": 10_000,
        "completion_tokens": 500,
        "prompt_tokens_details": { "cached_tokens": 9_000 },
    });
    p.ask();
    assert_eq!(p.used(), 3_300);
    p.w.chat(PERSONAL_Q, json!({}));
    p.w.chat(PLAIN_Q, json!({ "mode": "extractive" }));
    assert_eq!(p.used(), 3_300);
}

/// Streams `body` with this `cf-aig-cache-status`, then breaks off if asked.
fn stream(p: &People, cache: &'static str, broken: bool) {
    p.w.p.fake.streams.borrow_mut().push(Box::new(move |r| {
        r.url.starts_with(GATEWAY).then(|| {
            let mut pieces = vec![Ok(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Plant in November.\"}}]}\n\n"
                    .to_vec(),
            )];
            if broken {
                pieces.push(Err("reset".to_owned()));
            }
            Ok(StreamedResponse {
                status: 200,
                headers: vec![("cf-aig-cache-status".into(), cache.into())],
                body: Box::pin(futures_util::stream::iter(pieces)),
            })
        })
    }));
}

#[test]
fn a_streamed_answer_is_counted_once_and_estimated_when_the_model_does_not_say() {
    for broken in [false, true] {
        let p = people(json!("free"));
        stream(&p, "MISS", broken);
        p.w.chat(PLAIN_Q, json!({ "stream": true }));
        let u = p.usage();
        assert_eq!(u["models"][0]["answers"], 1);
        let sent = p.w.completions()[0].1["messages"].clone();
        let chars: usize = sent
            .as_array()
            .unwrap()
            .iter()
            .map(|m| crate::lang::js::len(m["content"].as_str().unwrap()))
            .sum();
        let estimate = (chars + "Plant in November.".len()).div_ceil(4);
        assert_eq!(p.used(), estimate as u64);
    }
    let p = people(json!("free"));
    stream(&p, "HIT", false);
    p.w.chat(PLAIN_Q, json!({ "stream": true }));
    assert_eq!(p.used(), 0, "a cached answer takes nothing");
}

#[test]
fn an_api_key_and_a_worker_with_no_counter_have_nothing_to_show() {
    let p = people(json!("free"));
    p.w.set_auth(caller_token(), &auth());
    assert_eq!(p.usage_as(caller_token()).status, 404);
    assert_eq!(p.usage_as("sk_shamwari_nobody").status, 503);
    p.ask();
    assert!(p.w.p.fake.people.borrow().is_empty());

    let w = World::new();
    w.set_auth(caller_token(), &person("person_a"));
    assert_eq!(w.chat(PLAIN_Q, json!({})).status, 200);
    assert!(w.requests().iter().any(|r| r.url.contains("rollup")));
    assert!(block_on(async { w.p.fake.people.borrow().is_empty() }));
}

/// A chat longer than the short window: 60 questions and their answers.
fn long_chat() -> Vec<Value> {
    (0..60)
        .flat_map(|i| {
            [
                json!({ "role": "user", "content": format!("Question {i} about maize") }),
                json!({ "role": "assistant", "content": format!("Answer {i}") }),
            ]
        })
        .collect()
}

fn asks(q: &str) -> Value {
    json!({ "role": "user", "content": q })
}

/// One more question about the same thing.
const WEEDING_Q: &str = "And when do I weed it?";

impl People {
    fn send(&self, messages: Vec<Value>, extra: Value) -> Resp {
        let mut body = json!({ "messages": messages });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let bearer = format!("Bearer {}", caller_token());
        self.w.post_with(
            "/v1/chat/completions",
            &body,
            &[
                ("Authorization", &bearer),
                ("Content-Type", "application/json"),
            ],
        )
    }
    /// The messages of the `i`th completion, and the affinity it was sent with.
    fn sent(&self, i: usize) -> (Vec<Value>, Option<String>) {
        let messages = self.w.completions()[i].1["messages"].clone();
        let to_gateway = self
            .w
            .requests()
            .into_iter()
            .filter(|r| r.url.starts_with(GATEWAY));
        let request = to_gateway.into_iter().nth(i).unwrap();
        let affinity = request
            .headers
            .into_iter()
            .find(|(k, _)| k == "x-session-affinity");
        (
            messages.as_array().unwrap().clone(),
            affinity.map(|(_, v)| v),
        )
    }
}

#[test]
fn a_long_chat_goes_to_the_model_whole_on_plus_and_pro() {
    for plan in ["plus", "pro"] {
        let p = people(json!(plan));
        let mut chat = long_chat();
        chat.push(asks(WEEDING_Q));
        let r = p.send(chat.clone(), json!({}));
        assert_eq!(r.body_json()["shamwari"]["memory_chars"], 1_080_000);
        let (mut messages, affinity) = p.sent(0);
        // What does not change comes first, this question's sources just
        // before the question.
        assert_eq!(messages.remove(0)["content"], crate::ground::BASE);
        let sources = messages.remove(messages.len() - 2);
        assert_eq!(sources["role"], "system");
        assert!(sources["content"]
            .as_str()
            .unwrap()
            .starts_with("--- SOURCES ---"));
        assert_eq!(messages, chat);
        assert_eq!(affinity.unwrap().len(), 32);
    }
}

#[test]
fn a_long_chat_is_cut_to_the_last_few_messages_on_free_or_a_plan_that_is_not_known() {
    for plan in [json!("free"), json!("custom")] {
        let p = people(plan);
        let mut chat = long_chat();
        chat.push(asks(WEEDING_Q));
        let r = p.send(chat, json!({}));
        assert_eq!(r.body_json()["shamwari"]["memory_chars"], 0);
        let (messages, affinity) = p.sent(0);
        assert!(messages.len() <= crate::limits::MAX_MESSAGES + 1);
        assert_eq!(messages.last(), Some(&asks(WEEDING_Q)));
        assert_eq!(affinity, None);
    }
    // Nothing to tell a caller who is not a signed-in person.
    let w = World::new();
    let r = w.chat(PLAIN_Q, json!({})).body_json();
    assert!(r["shamwari"].get("memory_chars").is_none());
}

#[test]
fn an_earlier_personal_question_is_never_sent_whatever_the_plan() {
    for plan in ["pro", "free"] {
        let p = people(json!(plan));
        let mut chat = vec![
            asks("My salary is 900 dollars, what tax do I pay?"),
            json!({ "role": "assistant", "content": "The cited passage." }),
        ];
        chat.extend(long_chat().into_iter().take(6));
        chat.push(asks(WEEDING_Q));
        assert_eq!(p.send(chat, json!({})).status, 200);
        let sent = json!(p.sent(0).0).to_string();
        assert!(!sent.contains("900 dollars"));
        assert!(!sent.contains("The cited passage."));
        assert!(sent.contains("Question 2 about maize"));
    }
}

#[test]
fn the_last_step_is_sent_the_short_window() {
    for stream in [false, true] {
        let p = people(json!("pro"));
        p.w.settings().gateway_fails = true;
        let mut chat = long_chat();
        chat.push(asks(WEEDING_Q));
        assert_eq!(p.send(chat, json!({ "stream": stream })).status, 200);
        assert!(p.sent(0).0.len() > 100);
        let calls = p.w.p.fake.ai_calls.borrow();
        let last = calls.last().unwrap().1["messages"]
            .as_array()
            .unwrap()
            .len();
        assert!(last <= crate::limits::MAX_MESSAGES + 1, "{last}");
    }
}

#[test]
fn a_chat_is_summarised_when_the_device_asks_with_nothing_looked_up_or_kept() {
    let p = people(json!("pro"));
    let r = p.send(long_chat(), json!({ "summarise": true, "reach": "r2" }));
    assert_eq!(r.status, 200);
    let (messages, _) = p.sent(0);
    let mut expected = long_chat();
    expected.push(asks(crate::memory::SUMMARY_REQUEST));
    assert_eq!(messages[1..], expected);
    // Not held to the length of an answer on a small screen.
    assert_eq!(p.w.completions()[0].1["max_tokens"], 2_048);
    assert!(p.w.core().is_empty());
    assert_eq!(p.w.embeds(), 0);
    assert!(!p.w.collections().contains(&"conversations".to_owned()));

    // With no model, better no summary than one of the short window.
    p.w.settings().gateway_fails = true;
    p.w.settings().fallback_fails = true;
    let r = p.send(long_chat(), json!({ "summarise": true }));
    assert_eq!(r.status, 503);
    let calls = p.w.p.fake.ai_calls.borrow();
    assert!(
        calls.last().unwrap().1["messages"]
            .as_array()
            .unwrap()
            .len()
            > 100
    );
}

#[test]
fn a_chat_is_not_summarised_on_free_or_when_its_latest_questions_are_personal() {
    let p = people(json!("free"));
    let r = p.send(long_chat(), json!({ "summarise": true }));
    assert_eq!(r.status, 403);
    assert_eq!(r.body_json(), json!({ "error": "summary_not_available" }));

    let p = people(json!("pro"));
    let mut chat = long_chat();
    chat.push(asks(PERSONAL_Q));
    assert_eq!(p.send(chat, json!({ "summarise": true })).status, 403);
    assert_eq!(
        p.send(long_chat(), json!({ "summarise": "yes" })).status,
        400
    );
    assert!(p.w.completions().is_empty());
}
