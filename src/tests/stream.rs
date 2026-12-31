//! `stream: true` on `/v1/chat/completions` and `/v1/responses`
//! (`stream.test.ts`, and the streaming cases of `responses.test.ts`,
//! `gateway.test.ts` and `idempotency.test.ts`). The JSON answer is unchanged;
//! a stream is `data:` events ending in `[DONE]`; a failure part way is
//! reported on the stream; and both rules hold as they do without one.

use super::world::*;
use crate::http::{Req, Resp};
use crate::platform::{AiOutput, ByteStream, StreamedResponse};
use crate::sse::{sse_data_lines, take_sse_events, Out};
use crate::testing::block_on;
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};

type Piece = Result<Vec<u8>, String>;

fn delta(text: &str) -> Piece {
    Ok(format!(
        "data: {}\n\n",
        json!({ "choices": [{ "delta": { "content": text }, "finish_reason": null }] })
    )
    .into_bytes())
}

fn end(reason: &str) -> Vec<Piece> {
    vec![
        Ok(format!(
            "data: {}\n\n",
            json!({ "choices": [{ "delta": {}, "finish_reason": reason }], "usage": { "prompt_tokens": 4, "completion_tokens": 3 } })
        )
        .into_bytes()),
        Ok(b"data: [DONE]\n\n".to_vec()),
    ]
}

fn body(pieces: Vec<Piece>) -> ByteStream {
    Box::pin(futures_util::stream::iter(pieces))
}

/// A world whose AI Gateway streams what `pieces` gives.
fn streaming(pieces: impl Fn() -> ByteStream + 'static) -> World {
    let w = World::new();
    w.p.fake.streams.borrow_mut().push(Box::new(move |r| {
        r.url.starts_with(GATEWAY).then(|| {
            Ok(StreamedResponse {
                status: 200,
                headers: vec![
                    ("content-type".into(), "text/event-stream".into()),
                    ("cf-aig-provider".into(), "workers-ai".into()),
                    ("cf-aig-model".into(), "@cf/zai-org/glm-5.3".into()),
                ],
                body: pieces(),
            })
        })
    }));
    w
}

const EXACT: &str = "@cf/qwen/qwen3.8-27b";

fn exact_streaming(served: &'static str) -> World {
    let mut cfg = env();
    cfg.direct_chat_models = Some(EXACT.into());
    let w = World::with(cfg);
    w.p.fake.streams.borrow_mut().push(Box::new(move |r| {
        r.url.starts_with(GATEWAY).then(|| {
            Ok(StreamedResponse {
                status: 200,
                headers: vec![
                    ("content-type".into(), "text/event-stream".into()),
                    ("cf-aig-provider".into(), "workers-ai".into()),
                    ("cf-aig-model".into(), served.into()),
                ],
                body: two_pieces(),
            })
        })
    }));
    w
}

#[test]
fn exact_model_streams_native_deltas_and_keeps_its_provenance() {
    let w = exact_streaming(EXACT);
    let r = w.chat(PLAIN_Q, json!({"stream": true, "model": EXACT}));
    assert!(is_stream(&r), "{r:?}");
    let ev = events(&r);
    assert_eq!(text(&ev), "Section 48 protects life.");
    assert!(ev.iter().all(|e| e["model"] == EXACT));
    assert_eq!(ev.last().unwrap()["shamwari"]["model_substituted"], false);
    assert_eq!(w.completions()[0].1["model"], format!("workers-ai/{EXACT}"));
    assert_eq!(w.completions()[0].1["stream"], true);
}

#[test]
fn exact_stream_refuses_substitution_before_any_delta_or_fallback() {
    let w = exact_streaming("@cf/zai-org/glm-5.3");
    let r = w.chat(PLAIN_Q, json!({"stream": true, "model": EXACT}));
    assert_eq!(r.status, 503, "{r:?}");
    assert_eq!(r.body_json()["error"], "inference_unavailable");
    assert_eq!(w.completions().len(), 1);
    assert_eq!(w.ai(), w.embeds());
    assert!(w.sink().is_empty());
}

fn two_pieces() -> ByteStream {
    let mut p = vec![delta("\n"), delta(" Section 48 "), delta("protects life.")];
    p.extend(end("stop"));
    body(p)
}

fn is_stream(r: &Resp) -> bool {
    r.status == 200
        && r.header("content-type")
            .is_some_and(|c| c.starts_with("text/event-stream"))
}

/// The JSON of every event but `[DONE]`, which must be the last.
fn events(r: &Resp) -> Vec<Value> {
    let mut buf = r.body.clone().into_bytes();
    let mut all = take_sse_events(&mut buf);
    assert!(buf.is_empty(), "a stream ends on a blank line");
    assert_eq!(all.pop().as_deref(), Some("data: [DONE]"));
    all.iter()
        .map(|e| serde_json::from_str(&sse_data_lines(e)).expect("JSON"))
        .collect()
}

fn text(events: &[Value]) -> String {
    events
        .iter()
        .filter_map(|e| e.pointer("/choices/0/delta/content")?.as_str())
        .collect()
}

#[test]
fn omitting_stream_or_sending_false_is_still_a_json_completion() {
    for extra in [json!({}), json!({ "stream": false })] {
        let w = streaming(two_pieces);
        let r = w.chat(PLAIN_Q, extra);
        assert_eq!(r.header("content-type"), Some("application/json"));
        assert_eq!(
            r.body_json()["choices"][0]["message"]["content"],
            "generated"
        );
        assert!(w.completions()[0].1.get("stream").is_none());
    }
}

#[test]
fn stream_true_is_the_pieces_as_they_came_then_the_whole_story_then_done() {
    let w = streaming(two_pieces);
    let r = w.chat_with(PLAIN_Q, json!({ "stream": true }), &[("Origin", SITE)]);
    assert!(is_stream(&r), "{r:?}");
    assert_eq!(r.header("access-control-allow-origin"), Some(SITE));
    assert_eq!(w.completions()[0].1["stream"], true);

    let ev = events(&r);
    assert_eq!(ev[0]["object"], "chat.completion.chunk");
    assert_eq!(
        ev[0]["choices"][0]["delta"],
        json!({ "role": "assistant", "content": "" })
    );
    // The blank opening is left out; every later piece is as it came.
    assert_eq!(ev[1]["choices"][0]["delta"]["content"], "Section 48 ");
    assert_eq!(ev[2]["choices"][0]["delta"]["content"], "protects life.");
    let last = ev.last().unwrap();
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        last["usage"],
        json!({ "prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7 })
    );
    assert_eq!(last["shamwari"]["grounded"], true);
    assert_eq!(
        last["shamwari"]["model_served"],
        "workers-ai/@cf/zai-org/glm-5.3"
    );
    assert!(ev.iter().all(|e| e["id"] == ev[0]["id"]));
    // What is kept is the answer the caller read.
    let kept = w.doc("conversations").unwrap();
    assert_eq!(kept["response"], "Section 48 protects life.");
    assert_eq!(w.doc("usageEvents").unwrap()["outputTokens"], 3);
}

#[test]
fn the_last_event_is_the_json_answer_without_its_text() {
    let ask_for = |stream: bool| {
        let w = World::new();
        w.settings().usage = json!({ "prompt_tokens": 120, "completion_tokens": 9 });
        w.chat(PLAIN_Q, json!({ "stream": stream }))
    };
    let whole = ask_for(false).body_json();
    let r = ask_for(true);
    // The gateway answered JSON to a stream request: framed as SSE anyway.
    assert!(is_stream(&r));
    let ev = events(&r);
    assert_eq!(text(&ev), whole["choices"][0]["message"]["content"]);
    let last = ev.last().unwrap();
    for k in ["model", "usage", "shamwari"] {
        assert_eq!(last[k], whole[k], "{k}");
    }
}

#[test]
fn an_answer_cut_off_by_the_limit_says_so() {
    let w = streaming(|| {
        let mut p = vec![delta("half")];
        p.extend(end("length"));
        body(p)
    });
    let ev = events(&w.chat(PLAIN_Q, json!({ "stream": true })));
    let last = ev.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(last["shamwari"]["truncated"], true);
}

#[test]
fn a_non_boolean_stream_is_a_400_and_nothing_is_generated() {
    let w = streaming(two_pieces);
    let r = w.chat(PLAIN_Q, json!({ "stream": "yes" }));
    assert_eq!(r.status, 400);
    assert_eq!(r.body_json()["error"], "invalid_stream");
    assert_eq!(w.touched(), 0);
}

#[test]
fn inference_failure_with_no_ground_stays_a_json_503() {
    let w = World::new();
    w.settings().gateway_fails = true;
    w.settings().fallback_fails = true;
    w.settings().core = Some(std::rc::Rc::new(
        |b: &Value| json!({ "chunks": [], "hit": false, "scope": b["scope"] }),
    ));
    let r = w.chat(PLAIN_Q, json!({ "stream": true }));
    assert_eq!(r.status, 503);
    assert_eq!(r.header("content-type"), Some("application/json"));
    let j = r.body_json();
    assert_eq!(j["error"], "inference_unavailable");
    assert_eq!(j["reasons"].as_array().unwrap().len(), 2);
}

#[test]
fn a_blank_gateway_stream_falls_through_to_workers_ai_before_anything_is_promised() {
    let w = streaming(|| {
        let mut p = vec![delta("\n\n")];
        p.extend(end("stop"));
        body(p)
    });
    w.p.fake.ai_streams.borrow_mut().push(Box::new(|_, input| {
        assert_eq!(input["stream"], true);
        Some(Ok(AiOutput::Stream(body(vec![
            Ok(b"data: {\"response\":\"fall\"}\n\n".to_vec()),
            Ok(b"data: {\"response\":\"back\"}\n\ndata: [DONE]\n\n".to_vec()),
        ]))))
    }));
    let ev = events(&w.chat(PLAIN_Q, json!({ "stream": true })));
    assert_eq!(text(&ev), "fallback");
    let last = ev.last().unwrap();
    assert_eq!(last["shamwari"]["inference_path"], "workers-ai");
    assert_eq!(last["shamwari"]["model_substituted"], true);
}

#[test]
fn a_gateway_stream_that_never_starts_is_given_up_for_workers_ai() {
    let w = streaming(|| Box::pin(futures_util::stream::pending()));
    // Every timer fires at once, so only what is ready beats it: Ground and the
    // fallback do, the hung stream does not.
    w.p.fake.timers_fire.set(true);
    let ev = events(&w.chat(PLAIN_Q, json!({ "stream": true })));
    assert_eq!(text(&ev), "generated");
    assert_eq!(
        ev.last().unwrap()["shamwari"]["inference_path"],
        "workers-ai"
    );
}

#[test]
fn a_stream_that_breaks_off_says_so_on_the_stream_and_keeps_nothing() {
    let w = streaming(|| body(vec![delta("Section 48 "), Err("reset".into())]));
    let r = w.chat_with(
        PLAIN_Q,
        json!({ "stream": true }),
        &[("Idempotency-Key", "broken-1")],
    );
    assert!(is_stream(&r));
    let ev = events(&r);
    assert_eq!(text(&ev), "Section 48 ");
    assert_eq!(
        ev.last().unwrap()["error"],
        json!({ "message": "The answer stream ended before it finished.", "type": "server_error" })
    );
    assert!(!r.body.contains("reset"), "the reason stays in the log");
    assert!(w.doc("conversations").is_none());
    assert!(w.idem_keys().is_empty(), "the retry gets a proper answer");
}

#[test]
fn a_quiet_eof_and_an_upstream_error_are_not_a_finished_chat_or_a_replay() {
    for ending in [
        vec![],
        vec![Ok(
            b"data: {\"error\":{\"message\":\"private provider detail\"}}\n\ndata: [DONE]\n\n"
                .to_vec(),
        )],
        vec![Ok(b"data: {malformed-json}\n\ndata: [DONE]\n\n".to_vec())],
    ] {
        let w = streaming(move || {
            let mut pieces = vec![delta("partial")];
            pieces.extend(ending.clone());
            body(pieces)
        });
        let r = w.chat_with(
            PLAIN_Q,
            json!({ "stream": true }),
            &[("Idempotency-Key", "quiet-eof")],
        );
        let ev = events(&r);
        assert_eq!(text(&ev), "partial");
        assert_eq!(ev.last().unwrap()["error"]["type"], "server_error");
        assert!(!r.body.contains("private provider detail"));
        assert!(w.doc("conversations").is_none());
        assert!(w.idem_keys().is_empty());
    }
}

#[test]
fn quiet_eof_mid_tool_call_is_not_a_completed_chat_call() {
    let w = streaming(|| {
        body(vec![calls(json!({
            "index": 0, "id": "call_1", "type": "function",
            "function": {"name": "write_file", "arguments": "{\"path\":"}
        }))])
    });
    let r = w.chat_with(
        PLAIN_Q,
        json!({"stream": true, "tools": [{"function": {"name": "write_file"}}]}),
        &[
            ("X-Shamwari-Channel", "factory"),
            ("Idempotency-Key", "partial-tool"),
        ],
    );
    assert!(is_stream(&r), "{r:?}");
    let ev = events(&r);
    assert_eq!(ev.last().unwrap()["error"]["type"], "server_error");
    assert!(!ev
        .iter()
        .any(|e| e["choices"][0]["finish_reason"] == "tool_calls"));
    assert!(w.idem_keys().is_empty());
}

/// A caller that stops listening after `left` more events.
struct Impatient {
    left: Cell<usize>,
    got: RefCell<String>,
}

impl Out for Impatient {
    fn start(&self, _head: Resp) {}
    fn send(&self, events: &str) -> bool {
        if self.left.get() == 0 {
            return false;
        }
        self.left.set(self.left.get() - 1);
        self.got.borrow_mut().push_str(events);
        true
    }
    fn end(&self) {}
}

#[test]
fn an_answer_the_caller_stops_is_read_no_further_and_is_metered_but_not_replayed() {
    let read = std::rc::Rc::new(Cell::new(0));
    let r = read.clone();
    let w = streaming(move || {
        let r = r.clone();
        Box::pin(futures_util::stream::iter((0..50).map(move |i| {
            r.set(i + 1);
            delta("word ")
        })))
    });
    let out = Impatient {
        // The role and two pieces.
        left: Cell::new(3),
        got: RefCell::default(),
    };
    let req = Req {
        method: "POST".into(),
        url: "https://gw.example/v1/chat/completions".into(),
        headers: vec![
            ("authorization".into(), format!("Bearer {}", caller_token())),
            ("idempotency-key".into(), "stopped-1".into()),
        ],
        body: ask(PLAIN_Q, json!({ "stream": true })).to_string(),
    };
    block_on(crate::router::serve(&w.p, &w.cfg, req, &out, |_| ()));
    assert_eq!(read.get(), 3, "the model is stopped");
    assert_eq!(out.got.borrow().matches("word ").count(), 2);
    assert!(w.doc("usageEvents").is_some());
    assert!(w.idem_keys().is_empty());
}

#[test]
fn rule1_a_personal_question_streams_the_cited_passage_and_reaches_no_provider() {
    let w = streaming(two_pieces);
    let r = w.chat(PERSONAL_Q, json!({ "stream": true }));
    assert!(is_stream(&r));
    let ev = events(&r);
    assert_eq!(w.provider_calls(), 0);
    let last = ev.last().unwrap();
    assert_eq!(last["model"], "shamwari-extractive");
    assert_eq!(last["shamwari"]["answered_without_own_information"], true);
    assert!(!text(&ev).is_empty());
    assert!(w.doc("conversations").is_none());
}

#[test]
fn rule1_an_explicit_personal_scope_is_the_same_409() {
    let w = streaming(two_pieces);
    let r = w.chat(PLAIN_Q, json!({ "stream": true, "scope": "personal" }));
    assert_eq!(r.status, 409);
    assert_eq!(r.header("content-type"), Some("application/json"));
    assert_eq!(w.provider_calls(), 0);
}

#[test]
fn rule2_what_is_kept_from_a_stream_carries_the_same_training_terms() {
    let kept = |stream: bool, headers: &[(&str, &str)]| {
        let w = World::new();
        w.chat_with(PLAIN_Q, json!({ "stream": stream }), headers);
        w.doc("conversations").map(|mut d| {
            for k in ["requestId", "createdAt", "lastMessageAt"] {
                d[k] = Value::Null;
            }
            d
        })
    };
    assert!(kept(true, &[]).is_some());
    assert_eq!(kept(true, &[]), kept(false, &[]));
    for channel in ["sms", "pwa"] {
        let h = [("X-Shamwari-Channel", channel)];
        assert_eq!(kept(true, &h), kept(false, &h), "{channel}");
    }
}

#[test]
fn a_retry_with_the_same_key_replays_the_stream_and_generates_nothing() {
    let w = streaming(two_pieces);
    let send = |stream: bool| {
        w.chat_with(
            PLAIN_Q,
            json!({ "stream": stream }),
            &[("Idempotency-Key", "retry-1")],
        )
    };
    let first = send(true);
    let again = send(true);
    assert_eq!(w.completions().len(), 1);
    assert!(is_stream(&again));
    assert_eq!(first.header("idempotent-replayed"), None);
    assert_eq!(again.header("idempotent-replayed"), Some("true"));
    let (a, b) = (events(&first), events(&again));
    assert_eq!(text(&a), text(&b));
    assert_eq!(a.last(), b.last());
    // The same key without a stream is another request.
    assert_eq!(send(false).status, 422);
}

#[test]
fn compact_does_not_apply_to_a_stream() {
    let w = streaming(two_pieces);
    let r = w.chat(PLAIN_Q, json!({ "stream": true, "format": "compact" }));
    assert!(is_stream(&r));
    assert_eq!(text(&events(&r)), "Section 48 protects life.");
}

// /v1/responses

fn respond(w: &World, extra: Value) -> Resp {
    let mut b = json!({ "input": PLAIN_Q, "stream": true });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    w.post("/v1/responses", &b)
}

#[test]
fn responses_stream_as_numbered_named_events_that_end_with_the_whole_response() {
    let w = streaming(two_pieces);
    let r = respond(&w, json!({ "metadata": { "ticket": "A-1" } }));
    assert!(is_stream(&r), "{r:?}");
    let ev = events(&r);
    let kinds: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    for (i, e) in ev.iter().enumerate() {
        assert_eq!(e["sequence_number"], i);
        let kind = e["type"].as_str().unwrap();
        assert!(r.body.contains(&format!("event: {kind}\ndata: ")));
    }
    let created = &ev[0]["response"];
    assert_eq!(created["status"], "in_progress");
    assert_eq!(created["output"], json!([]));
    assert_eq!(ev[4]["delta"], "Section 48 ");
    let done = &ev.last().unwrap()["response"];
    assert_eq!(done["id"], created["id"]);
    assert_eq!(done["status"], "completed");
    assert_eq!(
        done["output"][0]["content"][0]["text"],
        "Section 48 protects life."
    );
    assert_eq!(done["output"][0]["id"], ev[4]["item_id"]);
    assert_eq!(done["usage"]["total_tokens"], 7);
    assert_eq!(done["metadata"], json!({ "ticket": "A-1" }));
    assert_eq!(done["shamwari"]["grounded"], true);
}

#[test]
fn a_cut_or_broken_answer_ends_the_responses_stream_as_what_it_is() {
    let cut = streaming(|| {
        let mut p = vec![delta("half")];
        p.extend(end("length"));
        body(p)
    });
    let ev = events(&respond(&cut, json!({})));
    let last = ev.last().unwrap();
    assert_eq!(last["type"], "response.incomplete");
    assert_eq!(
        last["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );

    let quiet = streaming(|| body(vec![delta("half")]));
    let ev = events(&respond(&quiet, json!({})));
    assert_eq!(ev.last().unwrap()["type"], "response.failed");
    assert_eq!(ev.last().unwrap()["response"]["status"], "failed");

    let broken = streaming(|| body(vec![delta("half"), Err("reset".into())]));
    let ev = events(&respond(&broken, json!({})));
    let last = ev.last().unwrap();
    assert_eq!(last["type"], "response.failed");
    assert_eq!(last["response"]["status"], "failed");
    assert_eq!(last["response"]["error"]["type"], "server_error");
}

#[test]
fn a_refusal_or_a_failure_is_json_in_the_spec_shape_even_when_a_stream_was_asked() {
    let w = streaming(two_pieces);
    let r = respond(&w, json!({ "scope": "personal" }));
    assert_eq!(r.status, 409);
    assert_eq!(r.body_json()["error"]["param"], "scope");
    let r = respond(&w, json!({ "stream": "yes" }));
    assert_eq!(r.status, 400);
    assert_eq!(r.body_json()["error"]["param"], "stream");
    assert_eq!(w.provider_calls(), 0);
}

#[test]
fn rule1_a_personal_question_on_responses_streams_the_passage_with_no_provider() {
    let w = streaming(two_pieces);
    let r = respond(&w, json!({ "input": PERSONAL_Q }));
    let ev = events(&r);
    assert_eq!(ev.last().unwrap()["type"], "response.completed");
    assert_eq!(w.provider_calls(), 0);
}

fn calls(delta: Value) -> Piece {
    Ok(format!(
        "data: {}\n\n",
        json!({ "choices": [{ "delta": { "tool_calls": [delta] }, "finish_reason": null }] })
    )
    .into_bytes())
}

#[test]
fn a_tool_call_is_streamed_as_it_came_and_replayed_whole() {
    let opening = json!({ "index": 0, "id": "call_1", "type": "function", "function": { "name": "write_file", "arguments": "" } });
    let rest = json!({ "index": 0, "function": { "arguments": "{\"path\":\"README.md\"}" } });
    // Some models end a request to call tools with a plain "stop".
    for reason in ["tool_calls", "stop"] {
        let (a, b) = (opening.clone(), rest.clone());
        let w = streaming(move || {
            let mut p = vec![calls(a.clone()), calls(b.clone())];
            p.extend(end(reason));
            body(p)
        });
        let ask = json!({ "stream": true, "tools": [{ "function": { "name": "write_file" } }] });
        let headers = [
            ("X-Shamwari-Channel", "factory"),
            ("Idempotency-Key", "tool-key-1"),
        ];
        let r = w.chat_with(PLAIN_Q, ask.clone(), &headers);
        assert!(is_stream(&r), "{r:?}");
        let ev = events(&r);
        let sent: Vec<&Value> = ev
            .iter()
            .filter_map(|e| e.pointer("/choices/0/delta/tool_calls"))
            .collect();
        assert_eq!(sent, [&json!([opening]), &json!([rest])]);
        assert_eq!(text(&ev), "");
        assert_eq!(
            ev.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls"
        );

        let again = events(&w.chat_with(PLAIN_Q, ask, &headers));
        assert_eq!(
            again[1]["choices"][0]["delta"],
            json!({ "tool_calls": [opening, rest] })
        );
        assert_eq!(w.completions().len(), 1);
    }
}
