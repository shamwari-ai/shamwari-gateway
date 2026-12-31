//! Port of `shamwari/gateway/src/sse.ts`: server-sent events for
//! `/v1/chat/completions` and `/v1/responses`.
//!
//! Framing is the OpenAI / Open Responses contract: each event is
//! `data: <json>\n\n` (Responses also names the event), and a stream ends with
//! `data: [DONE]\n\n`. A caller that does not ask for a stream never reaches
//! this module.
//!
//! Also here: [`Out`], where a streamed answer goes. TypeScript answers with a
//! `ReadableStream` and finishes the work (usage, the conversation row, the
//! idempotency store) in `ctx.waitUntil`. Here the handler itself stays alive
//! until all of that is done and writes to an [`Out`] on the way, so nothing
//! has to outlive it: `worker_entry` runs the whole handler in `waitUntil` and
//! gives the caller the other end of the pipe.

use crate::http::Resp;
use crate::platform::ByteStream;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::cell::RefCell;

pub const SSE_DONE: &str = "data: [DONE]\n\n";

/// The head of every streamed answer: status 200 and the SSE headers.
pub fn sse_head() -> Resp {
    Resp {
        status: 200,
        headers: vec![
            (
                "content-type".into(),
                "text/event-stream; charset=utf-8".into(),
            ),
            ("cache-control".into(), "no-cache".into()),
            ("connection".into(), "keep-alive".into()),
        ],
        body: String::new(),
    }
}

/// Where a streamed answer goes.
///
/// A handler that streams calls [`Out::start`] once, [`Out::send`] for every
/// event and [`Out::end`] after the last one; what it returns afterwards is
/// not sent to anybody. A handler that never calls `start` answers with the
/// [`Resp`] it returns.
pub trait Out {
    /// The status and headers. The body of `head` is ignored.
    fn start(&self, head: Resp);
    /// One or more whole events. `false`: nobody is listening any more.
    fn send(&self, events: &str) -> bool;
    /// Nothing more is coming.
    fn end(&self);
}

/// An [`Out`] that keeps the whole stream as one body: for a caller inside
/// this Worker (a channel) and for the tests.
#[derive(Default)]
pub struct Collect(RefCell<Option<Resp>>);

impl Collect {
    /// The streamed answer, or `None` when nothing was streamed.
    pub fn take(&self) -> Option<Resp> {
        self.0.borrow_mut().take()
    }
}

impl Out for Collect {
    fn start(&self, head: Resp) {
        *self.0.borrow_mut() = Some(Resp {
            body: String::new(),
            ..head
        });
    }
    fn send(&self, events: &str) -> bool {
        if let Some(r) = self.0.borrow_mut().as_mut() {
            r.body.push_str(events);
        }
        true
    }
    fn end(&self) {}
}

/// One `data:` event.
pub fn sse_data(payload: &Value) -> String {
    format!("data: {payload}\n\n")
}

/// A named event whose `event:` line matches `type` in the body, as Open
/// Responses requires.
pub fn sse_event(kind: &str, payload: &Value) -> String {
    format!("event: {kind}\ndata: {payload}\n\n")
}

/// The complete events (blank-line delimited) at the front of `buf`, which
/// keeps what is left. `\r\n` is accepted, so a proxy that rewrites line
/// endings still parses. Bytes, not text: a character may arrive in two halves.
pub fn take_sse_events(buf: &mut Vec<u8>) -> Vec<String> {
    let mut events = Vec::new();
    let mut from = 0;
    let mut i = 0;
    while i < buf.len() {
        if buf[i] != b'\n' {
            i += 1;
            continue;
        }
        let next = match buf.get(i + 1) {
            Some(b'\n') => i + 2,
            Some(b'\r') if buf.get(i + 2) == Some(&b'\n') => i + 3,
            _ => {
                i += 1;
                continue;
            }
        };
        events.push(String::from_utf8_lossy(&buf[from..i]).into_owned());
        from = next;
        i = next;
    }
    buf.drain(..from);
    events
}

/// The `data:` payload of one event, with multi-line data joined by newlines.
pub fn sse_data_lines(event: &str) -> String {
    event
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .filter_map(|l| l.strip_prefix("data:"))
        .map(|l| l.strip_prefix(' ').unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n")
}

/// One piece of a model's answer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UpstreamDelta {
    pub text: String,
    pub finish_reason: Option<String>,
    /// Pieces of the tools the model asks to call, passed on as they came.
    pub tool_calls: Vec<Value>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// How much of the input the provider had already seen, when it says.
    pub cached_tokens: Option<u64>,
    /// Explicit provider completion, including the legacy Workers AI usage trailer.
    terminal: bool,
}

/// How much of the input the provider had just seen, from a usage block.
pub fn cached_tokens(usage: &Value) -> u64 {
    usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Upstream {
    Delta(UpstreamDelta),
    Done,
    Error,
}

/// One upstream SSE payload as a content delta.
///
/// Handles OpenAI chat chunks (`choices[0].delta.content`), Workers AI's
/// `{ response }` tokens, and the `[DONE]` sentinel. Reasoning tokens are
/// ignored: the path that does not stream reads `message.content` only.
pub fn parse_upstream_delta(data: &str) -> Option<Upstream> {
    if data.is_empty() {
        return None;
    }
    if data == "[DONE]" {
        return Some(Upstream::Done);
    }
    let j: Value = serde_json::from_str(data).ok()?;
    let j = j.as_object()?;
    // Don't include provider-controlled errors (which can contain input) in logs.
    if j.get("error").is_some_and(|e| !e.is_null()) || j.get("success") == Some(&Value::Bool(false))
    {
        return Some(Upstream::Error);
    }
    let tokens = |k: &str| {
        j.get("usage")
            .and_then(|u| u.get(k))
            .and_then(Value::as_u64)
    };
    let text_of = |v: Option<&Value>| v.and_then(Value::as_str).map(str::to_owned);
    let choice = j.get("choices").and_then(|c| c.get(0));
    // Workers AI ends a direct stream with an empty `{ response }` that holds
    // the totals; the chunks before it count piece by piece.
    let (text, finish_reason, tool_calls) = match text_of(j.get("response")) {
        Some(t) => (t, text_of(j.get("finish_reason")), Vec::new()),
        None => (
            text_of(choice.and_then(|c| c.pointer("/delta/content")))
                .or_else(|| text_of(choice.and_then(|c| c.pointer("/message/content"))))
                .unwrap_or_default(),
            text_of(choice.and_then(|c| c.get("finish_reason"))),
            ["/delta/tool_calls", "/message/tool_calls"]
                .into_iter()
                .find_map(|at| choice?.pointer(at)?.as_array())
                .cloned()
                .unwrap_or_default(),
        ),
    };
    let terminal = finish_reason.as_ref().is_some_and(|s| !s.is_empty())
        || (j.get("response").and_then(Value::as_str) == Some("")
            && tokens("prompt_tokens").is_some()
            && tokens("completion_tokens").is_some());
    Some(Upstream::Delta(UpstreamDelta {
        text,
        finish_reason,
        tool_calls,
        input_tokens: tokens("prompt_tokens"),
        output_tokens: tokens("completion_tokens"),
        cached_tokens: j.get("usage").map(cached_tokens).filter(|n| *n > 0),
        terminal,
    }))
}

/// Reads an SSE body as upstream deltas. Stops at `[DONE]` or the end of the
/// body. Dropping it stops the upstream.
pub struct Deltas {
    /// `None` once the end was seen.
    body: Option<ByteStream>,
    buf: Vec<u8>,
    ready: std::collections::VecDeque<UpstreamDelta>,
    terminal: bool,
    failure: Option<String>,
}

impl Deltas {
    pub fn new(body: ByteStream) -> Self {
        Deltas {
            body: Some(body),
            buf: Vec::new(),
            ready: Default::default(),
            terminal: false,
            failure: None,
        }
    }

    fn take(&mut self, event: &str) {
        if self.body.is_none() {
            return;
        }
        let data = sse_data_lines(event);
        match parse_upstream_delta(&data) {
            Some(Upstream::Delta(d)) => {
                // Usage-only chunks after a finishing choice are allowed.
                if self.terminal && (!d.text.is_empty() || !d.tool_calls.is_empty()) {
                    self.stop_with_error("provider sent data after completion");
                } else {
                    self.terminal |= d.terminal;
                    self.ready.push_back(d);
                }
            }
            Some(Upstream::Done) => {
                self.terminal = true;
                self.body = None;
            }
            Some(Upstream::Error) => self.stop_with_error("provider reported an error"),
            None if !data.is_empty() => self.stop_with_error("invalid provider stream event"),
            None => {}
        }
    }

    fn stop_with_error(&mut self, reason: &str) {
        self.failure = Some(reason.to_owned());
        self.body = None;
    }

    /// The next delta, `None` at the end. `Err`: the stream broke off.
    pub async fn next(&mut self) -> Result<Option<UpstreamDelta>, String> {
        loop {
            if let Some(d) = self.ready.pop_front() {
                return Ok(Some(d));
            }
            if let Some(reason) = self.failure.take() {
                return Err(reason);
            }
            let Some(body) = self.body.as_mut() else {
                return Ok(None);
            };
            match body.next().await {
                Some(Ok(bytes)) => {
                    self.buf.extend_from_slice(&bytes);
                    for e in take_sse_events(&mut self.buf) {
                        self.take(&e);
                    }
                }
                Some(Err(e)) => {
                    self.body = None;
                    return Err(e);
                }
                None => {
                    // A last event with no blank line after it still counts.
                    let rest = std::mem::take(&mut self.buf);
                    self.take(&String::from_utf8_lossy(&rest));
                    self.body = None;
                    if !self.terminal && self.failure.is_none() {
                        self.stop_with_error("provider stream ended without completion");
                    }
                }
            }
        }
    }
}

/// What every `chat.completion.chunk` of one answer shares.
#[derive(Debug, Clone)]
pub struct ChunkHead {
    pub id: Value,
    pub model: Value,
    /// Seconds since the epoch.
    pub created: u64,
}

impl ChunkHead {
    /// One chunk; `extra` is the usage and the `shamwari` object of the last one.
    pub fn chunk(&self, delta: Value, finish: Option<&str>, extra: Map<String, Value>) -> String {
        let mut out = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
        });
        if let Some(o) = out.as_object_mut() {
            o.extend(extra);
        }
        sse_data(&out)
    }

    /// The role, which opens every answer.
    pub fn open(&self) -> String {
        self.chunk(
            json!({ "role": "assistant", "content": "" }),
            None,
            Map::new(),
        )
    }

    pub fn text(&self, text: &str) -> String {
        self.chunk(json!({ "content": text }), None, Map::new())
    }

    /// Tools the model asks to call, or a piece of that.
    pub fn tool_calls(&self, calls: &[Value]) -> String {
        self.chunk(json!({ "tool_calls": calls }), None, Map::new())
    }

    /// The last chunk, with the usage and `shamwari` of the finished answer.
    pub fn finish(&self, answer: &Value) -> String {
        let usage = |k: &str| {
            answer
                .pointer(&format!("/usage/{k}"))
                .and_then(Value::as_u64)
        };
        let input = usage("prompt_tokens").unwrap_or(0);
        let output = usage("completion_tokens").unwrap_or(0);
        let mut extra = Map::new();
        extra.insert(
            "usage".into(),
            json!({
                "prompt_tokens": input,
                "completion_tokens": output,
                "total_tokens": usage("total_tokens").unwrap_or(input + output),
            }),
        );
        if let Some(s) = answer.get("shamwari") {
            extra.insert("shamwari".into(), s.clone());
        }
        let reason = answer
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop");
        self.chunk(json!({}), Some(reason), extra)
    }
}

/// A finished chat completion as the SSE a `stream: true` caller would have
/// received: role, one content delta, a finish chunk with `shamwari`, then
/// `[DONE]`. Used for extractive answers and idempotent replays.
pub fn completion_json_to_sse(answer: &Value, created: u64) -> String {
    let head = ChunkHead {
        id: answer.get("id").cloned().unwrap_or(Value::Null),
        model: answer.get("model").cloned().unwrap_or(Value::Null),
        created,
    };
    let text = answer
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut out = head.open();
    if !text.is_empty() {
        out.push_str(&head.text(text));
    }
    if let Some(calls) = answer
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
        .filter(|c| !c.is_empty())
    {
        out.push_str(&head.tool_calls(calls));
    }
    out.push_str(&head.finish(answer));
    out.push_str(SSE_DONE);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::block_on;

    fn body(chunks: Vec<&'static [u8]>) -> ByteStream {
        Box::pin(futures_util::stream::iter(
            chunks.into_iter().map(|c| Ok(c.to_vec())),
        ))
    }

    fn all(chunks: Vec<&'static [u8]>) -> Vec<UpstreamDelta> {
        let mut d = Deltas::new(body(chunks));
        let mut out = vec![];
        block_on(async {
            while let Some(x) = d.next().await.unwrap() {
                out.push(x);
            }
        });
        out
    }

    fn texts(chunks: Vec<&'static [u8]>) -> Vec<String> {
        all(chunks).into_iter().map(|d| d.text).collect()
    }

    // sse.test.ts

    #[test]
    fn writes_data_events_and_the_done_sentinel_with_a_blank_line_between_them() {
        assert_eq!(sse_data(&json!({ "ok": true })), "data: {\"ok\":true}\n\n");
        assert_eq!(SSE_DONE, "data: [DONE]\n\n");
        assert_eq!(
            sse_event("response.created", &json!({ "type": "response.created" })),
            "event: response.created\ndata: {\"type\":\"response.created\"}\n\n"
        );
    }

    #[test]
    fn splits_a_buffer_on_blank_lines_and_keeps_a_partial_event() {
        let mut buf = b"data: one\n\ndata: two\n\ndata: thr".to_vec();
        assert_eq!(take_sse_events(&mut buf), ["data: one", "data: two"]);
        assert_eq!(buf, b"data: thr");
        assert_eq!(sse_data_lines("event: x\ndata: hello"), "hello");
    }

    #[test]
    fn accepts_the_line_endings_a_proxy_may_write() {
        let mut buf = b"event: x\r\ndata: one\r\n\r\ndata: two\r\n\r".to_vec();
        let events = take_sse_events(&mut buf);
        assert_eq!(events.len(), 1);
        assert_eq!(sse_data_lines(&events[0]), "one");
        buf.push(b'\n');
        let events = take_sse_events(&mut buf);
        assert_eq!(sse_data_lines(&events[0]), "two");
        assert!(buf.is_empty());
    }

    #[test]
    fn reads_openai_deltas_workers_ai_tokens_and_done() {
        assert_eq!(parse_upstream_delta("[DONE]"), Some(Upstream::Done));
        let text = |s: &str| match parse_upstream_delta(s) {
            Some(Upstream::Delta(d)) => d.text,
            other => panic!("{other:?}"),
        };
        assert_eq!(text(r#"{"choices":[{"delta":{"content":"Hi"}}]}"#), "Hi");
        assert_eq!(text(r#"{"choices":[{"message":{"content":"Yo"}}]}"#), "Yo");
        assert_eq!(text(r#"{"response":"yo"}"#), "yo");
        assert_eq!(parse_upstream_delta("not json"), None);
        assert_eq!(parse_upstream_delta(""), None);
    }

    #[test]
    fn reads_the_totals_from_the_last_piece_of_either_shape() {
        for s in [
            r#"{"response":"","usage":{"prompt_tokens":4,"completion_tokens":3}}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3}}"#,
        ] {
            let Some(Upstream::Delta(d)) = parse_upstream_delta(s) else {
                panic!("{s}")
            };
            assert_eq!((d.input_tokens, d.output_tokens), (Some(4), Some(3)));
            assert_eq!(d.text, "");
        }
    }

    #[test]
    fn a_character_split_across_two_reads_arrives_whole() {
        // "é" is 0xC3 0xA9.
        assert_eq!(
            texts(vec![
                b"data: {\"response\":\"caf\xC3",
                b"\xA9\"}\n\ndata: [DONE]\n\n"
            ]),
            ["café"]
        );
    }

    #[test]
    fn stops_at_done_whatever_follows_and_reads_a_last_event_with_no_blank_line() {
        assert_eq!(
            texts(vec![
                b"data: {\"response\":\"a\"}\n\ndata: [DONE]\n\ndata: {\"response\":\"b\"}\n\n"
            ]),
            ["a"]
        );
        // An unframed final JSON chunk is tolerated, but must not turn a
        // disconnected stream into a completed one.
        let mut d = Deltas::new(body(vec![
            b"data: {\"response\":\"a\"}\n\ndata: {\"response\":\"b\"}",
        ]));
        block_on(async {
            assert_eq!(d.next().await.unwrap().unwrap().text, "a");
            assert_eq!(d.next().await.unwrap().unwrap().text, "b");
            assert_eq!(
                d.next().await,
                Err("provider stream ended without completion".into())
            );
            assert_eq!(d.next().await, Ok(None));
        });
    }

    #[test]
    fn eof_after_explicit_finish_or_workers_ai_usage_trailer_is_complete() {
        for terminal in [
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            r#"data: {"response":"","usage":{"prompt_tokens":2,"completion_tokens":1}}"#,
        ] {
            let data = format!("data: {{\"response\":\"a\"}}\n\n{terminal}");
            let mut d = Deltas::new(Box::pin(futures_util::stream::iter(vec![Ok(
                data.into_bytes()
            )])));
            block_on(async {
                assert_eq!(d.next().await.unwrap().unwrap().text, "a");
                assert!(d.next().await.unwrap().unwrap().terminal);
                assert_eq!(d.next().await, Ok(None));
            });
        }
    }

    #[test]
    fn a_stream_that_breaks_off_is_an_error_after_what_arrived() {
        let mut d = Deltas::new(Box::pin(futures_util::stream::iter(vec![
            Ok(b"data: {\"response\":\"a\"}\n\n".to_vec()),
            Err("reset".to_owned()),
        ])));
        block_on(async {
            assert_eq!(d.next().await.unwrap().unwrap().text, "a");
            assert_eq!(d.next().await, Err("reset".to_owned()));
            assert_eq!(d.next().await, Ok(None));
        });
    }

    #[test]
    fn turns_a_finished_json_completion_into_role_content_finish_and_done() {
        let sse = completion_json_to_sse(
            &json!({
                "id": "abc",
                "model": "shamwari-economy",
                "choices": [{ "message": { "content": "Hello" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 },
                "shamwari": { "scope": "platform" },
            }),
            7,
        );
        assert_eq!(
            sse,
            concat!(
                r#"data: {"id":"abc","object":"chat.completion.chunk","created":7,"model":"shamwari-economy","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
                "\n\n",
                r#"data: {"id":"abc","object":"chat.completion.chunk","created":7,"model":"shamwari-economy","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}"#,
                "\n\n",
                r#"data: {"id":"abc","object":"chat.completion.chunk","created":7,"model":"shamwari-economy","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},"shamwari":{"scope":"platform"}}"#,
                "\n\n",
                "data: [DONE]\n\n",
            )
        );
    }
}
