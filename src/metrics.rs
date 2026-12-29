//! Port of `shamwari/gateway/src/metrics.ts`: privacy-safe request metrics for
//! Workers Analytics Engine.
//!
//! Every blob and double is a routing dimension or a count. Prompt text,
//! response text, API keys, owner ids, emails and query strings never enter a
//! data point: Analytics Engine is a metrics store, not a log of what people
//! asked. Without the `METRICS` binding nothing is read and nothing is written.
//!
//! Schema (dataset `shamwari_gateway`), in this order because its queries name
//! a column by its number:
//!
//! - index1 route
//! - blob1 to blob9: route, model, tier, status, cache status (hit | miss |
//!   none), scope, inference path, Ground (hit | miss | none), outcome (ok |
//!   error)
//! - double1 to double6: latency_ms, ttfb_ms, input tokens, output tokens,
//!   error (1 or 0), cache hit (1 or 0)

use crate::auth::js_trim;
use crate::http::Resp;
use crate::platform::Platform;
use crate::sse::{sse_data_lines, take_sse_events, Out};
use serde_json::{json, Value};
use std::cell::RefCell;

pub const METRICS_BINDING: &str = "METRICS";

const METRIC_ROUTES: [&str; 10] = [
    "/health",
    "/ready",
    "/v1/models",
    "/v1/usage",
    "/v1/profile/missing",
    "/v1/ground/context",
    "/v1/chat/completions",
    "/v1/responses",
    "/v1/channels/sms",
    "/v1/channels/ussd",
];
const SCOPES: [&str; 3] = ["platform", "community", "personal"];
const TIERS: [&str; 5] = ["economy", "standard", "premium", "extractive", "retrieval"];
const PATHS: [&str; 4] = ["gateway", "workers-ai", "extractive", "mind"];

/// One finished request.
#[derive(Debug, Clone, Default)]
pub struct Metric {
    pub route: String,
    pub status: u16,
    pub latency_ms: u64,
    pub ttfb_ms: u64,
    /// What the answer says about itself: `shamwari` and `usage`, no text.
    pub meta: Meta,
}

#[derive(Debug, Clone, Default)]
pub struct Meta {
    shamwari: Value,
    usage: Value,
}

fn safe_route(path: &str) -> &str {
    if METRIC_ROUTES.contains(&path) {
        path
    } else {
        "other"
    }
}

/// Model ids only: letters, digits, `@`, `/`, `.`, `_`, `:`, `-`. Anything else
/// is dropped.
fn safe_model(raw: Option<&str>) -> &str {
    let Some(raw) = raw.filter(|r| !r.is_empty()) else {
        return "none";
    };
    let id = js_trim(raw);
    let known = |b: u8| b.is_ascii_alphanumeric() || b"@._:/-".contains(&b);
    if (1..=80).contains(&id.len()) && id.bytes().all(known) {
        id
    } else {
        "unknown"
    }
}

fn hit_or_miss(v: Option<&Value>) -> &'static str {
    match v {
        Some(Value::Bool(true)) => "hit",
        Some(Value::Bool(false)) => "miss",
        _ => "none",
    }
}

/// The Analytics Engine point for one request.
pub fn metric_point(m: &Metric) -> Value {
    let said = |k: &str| m.meta.shamwari.get(k).and_then(Value::as_str);
    let one_of = |k: &str, allowed: &[&'static str]| {
        let v = said(k);
        *allowed.iter().find(|a| Some(**a) == v).unwrap_or(&"none")
    };
    let count = |k: &str| {
        let n = m.meta.usage.get(k).and_then(Value::as_f64);
        n.filter(|n| *n >= 0.0).unwrap_or(0.0)
    };
    let route = safe_route(&m.route);
    let cache = hit_or_miss(m.meta.shamwari.get("cache_hit"));
    let error = m.status >= 400;
    json!({
        "indexes": [route],
        "blobs": [
            route,
            safe_model(said("model_served")),
            one_of("tier", &TIERS),
            m.status.to_string(),
            cache,
            one_of("scope", &SCOPES),
            one_of("inference_path", &PATHS),
            hit_or_miss(m.meta.shamwari.get("grounded")),
            if error { "error" } else { "ok" },
        ],
        "doubles": [
            m.latency_ms,
            m.ttfb_ms,
            count("prompt_tokens"),
            count("completion_tokens"),
            u8::from(error),
            u8::from(cache == "hit"),
        ],
    })
}

/// What a stream has said about itself so far.
#[derive(Default)]
struct Seen {
    head: Option<(u16, u64)>,
    buf: Vec<u8>,
    meta: Meta,
    broken: bool,
}

/// An [`Out`] that passes a streamed answer on, and keeps only what its closing
/// chunk says about it. A piece of text is never parsed: it is skipped on the
/// absence of either marker.
pub struct Metered<'a, P: Platform> {
    p: &'a P,
    out: &'a dyn Out,
    route: String,
    started: u64,
    seen: RefCell<Seen>,
}

impl<'a, P: Platform> Metered<'a, P> {
    pub fn new(p: &'a P, out: &'a dyn Out, route: String) -> Self {
        Metered {
            p,
            out,
            route,
            started: p.now_ms(),
            seen: RefCell::default(),
        }
    }

    fn since_start(&self) -> u64 {
        self.p.now_ms().saturating_sub(self.started)
    }

    /// Milliseconds until the handler answered.
    pub fn answered(&self) -> u64 {
        self.since_start()
    }

    /// Record the finished request. `res` is its answer when it did not
    /// stream, and `ttfb_ms` when the handler returned it. Never fails: a
    /// metric must not fail a request.
    pub async fn record(self, res: &Resp, ttfb_ms: u64) {
        let latency_ms = self.since_start();
        let seen = self.seen.into_inner();
        let metric = match seen.head {
            Some((status, ttfb_ms)) => Metric {
                route: self.route,
                // The status line went out before the answer broke: 200 would
                // hide it.
                status: if seen.broken { 502 } else { status },
                latency_ms,
                ttfb_ms,
                meta: seen.meta,
            },
            None => Metric {
                route: self.route,
                status: res.status,
                latency_ms,
                ttfb_ms,
                meta: read_json(res),
            },
        };
        self.p
            .write_point(METRICS_BINDING, &metric_point(&metric))
            .await;
    }
}

/// The parts of a JSON answer a metric may use. One that cannot be read still
/// yields route, status and latency.
fn read_json(res: &Resp) -> Meta {
    let json = res
        .header("content-type")
        .is_some_and(|t| t.contains("application/json"));
    match json.then(|| serde_json::from_str::<Value>(&res.body)) {
        Some(Ok(mut body)) => meta_of(&mut body),
        _ => Meta::default(),
    }
}

fn meta_of(body: &mut Value) -> Meta {
    let mut take = |k: &str| body.get_mut(k).map(Value::take).unwrap_or_default();
    Meta {
        shamwari: take("shamwari"),
        usage: take("usage"),
    }
}

impl<P: Platform> Out for Metered<'_, P> {
    fn start(&self, head: Resp) {
        self.seen.borrow_mut().head = Some((head.status, self.since_start()));
        self.out.start(head);
    }

    fn send(&self, events: &str) -> bool {
        let seen = &mut *self.seen.borrow_mut();
        seen.buf.extend_from_slice(events.as_bytes());
        for event in take_sse_events(&mut seen.buf) {
            let data = sse_data_lines(&event);
            if !data.contains("\"shamwari\":") && !data.starts_with("{\"error\":") {
                continue;
            }
            let Ok(mut chunk) = serde_json::from_str::<Value>(&data) else {
                continue;
            };
            if chunk.get("error").is_some_and(|e| !e.is_null()) {
                seen.broken = true;
            } else if chunk.get("shamwari").is_some_and(Value::is_object) {
                seen.meta = meta_of(&mut chunk);
            }
        }
        self.out.send(events)
    }

    fn end(&self) {
        self.out.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::{sse_head, Collect};
    use crate::testing::{block_on, FakePlatform};

    const PROMPT: &str = "What is my tax if I earn 1200 USD?";
    const MODEL: &str = "workers-ai/@cf/zai-org/glm-5.3";
    const CHAT: &str = "/v1/chat/completions";

    fn meta(cache_hit: bool) -> Value {
        json!({ "tier": "standard", "scope": "platform", "grounded": true, "cache_hit": cache_hit,
                "inference_path": "gateway", "model_served": MODEL })
    }

    fn recorded(p: &FakePlatform) -> Value {
        let points = p.points.borrow();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].0, METRICS_BINDING);
        points[0].1.clone()
    }

    #[test]
    fn records_route_model_tier_status_cache_latency_and_tokens() {
        let p = metric_point(&Metric {
            route: CHAT.into(),
            status: 200,
            latency_ms: 42,
            ttfb_ms: 40,
            meta: Meta {
                shamwari: meta(true),
                usage: json!({ "prompt_tokens": 10, "completion_tokens": 5 }),
            },
        });
        let blobs =
            json!([CHAT, MODEL, "standard", "200", "hit", "platform", "gateway", "hit", "ok"]);
        assert_eq!(p["blobs"], blobs);
        assert_eq!(p["doubles"], json!([42, 40, 10.0, 5.0, 0, 1]));
        assert_eq!(p["indexes"], json!([CHAT]));
    }

    #[test]
    fn never_copies_text_into_a_blob_even_if_it_comes_as_a_model_or_a_tier() {
        let p = metric_point(&Metric {
            route: "/nope".into(),
            status: 503,
            meta: Meta {
                shamwari: json!({ "model_served": PROMPT, "tier": PROMPT, "scope": PROMPT,
                                  "inference_path": PROMPT, "grounded": PROMPT, "cache_hit": 1 }),
                usage: json!({ "prompt_tokens": PROMPT, "completion_tokens": -1 }),
            },
            ..Default::default()
        });
        let blobs =
            json!(["other", "unknown", "none", "503", "none", "none", "none", "none", "error"]);
        assert_eq!(p["blobs"], blobs);
        assert_eq!(p["doubles"], json!([0, 0, 0.0, 0.0, 1, 0]));
        assert_eq!(safe_model(None), "none");
        assert_eq!(safe_model(Some("")), "none");
        assert_eq!(safe_model(Some(" a/b ")), "a/b");
        assert_eq!(safe_model(Some("  ")), "unknown");
        assert_eq!(safe_model(Some(&"a".repeat(81))), "unknown");
    }

    #[test]
    fn reads_the_metadata_and_token_counts_of_a_json_answer_and_never_its_text() {
        let p = FakePlatform::new();
        let out = Collect::default();
        let res = Resp::json(
            &json!({
                "choices": [{ "message": { "content": format!("15 percent. {PROMPT}") } }],
                "usage": { "prompt_tokens": 11, "completion_tokens": 7 },
                "shamwari": meta(false),
            }),
            200,
        );
        block_on(Metered::new(&p, &out, CHAT.into()).record(&res, 4));
        let point = recorded(&p);
        assert_eq!(point["blobs"][2], "standard");
        assert_eq!(point["doubles"][1], 4);
        assert_eq!(point["doubles"][2], 11.0);
        assert!(!point.to_string().contains("15 percent"));
        assert!(!point.to_string().contains("1200"));
    }

    fn stream(pieces: &[&str]) -> Value {
        let p = FakePlatform::new();
        let out = Collect::default();
        let metered = Metered::new(&p, &out, CHAT.into());
        metered.start(sse_head());
        for piece in pieces {
            assert!(metered.send(piece));
        }
        metered.end();
        let unused = Resp::json(&json!({ "shamwari": { "tier": "premium" } }), 500);
        block_on(metered.record(&unused, 0));
        assert_eq!(out.take().unwrap().body, pieces.concat());
        recorded(&p)
    }

    #[test]
    fn reads_the_closing_chunk_of_a_stream_wherever_it_was_split_and_never_the_text() {
        let text = format!("{PROMPT} \"shamwari\": {{\"tier\":\"premium\"}}");
        let whole = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            json!({ "choices": [{ "delta": { "content": text } }] }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }], "shamwari": meta(false),
                    "usage": { "prompt_tokens": 11, "completion_tokens": 7 } }),
        );
        let pieces: Vec<&str> = (0..whole.len())
            .step_by(17)
            .map(|i| &whole[i..whole.len().min(i + 17)])
            .collect();
        let point = stream(&pieces);
        let blobs =
            json!([CHAT, MODEL, "standard", "200", "miss", "platform", "gateway", "hit", "ok"]);
        assert_eq!(point["blobs"], blobs);
        assert_eq!(point["doubles"][2], 11.0);
        assert_eq!(point["doubles"][3], 7.0);
    }

    #[test]
    fn counts_an_answer_that_broke_half_way_as_an_error_though_its_status_line_said_200() {
        let point = stream(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"The rate\"}}]}\n\n",
            "data: {\"error\":{\"message\":\"The answer stream ended before it finished.\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n",
        ]);
        assert_eq!(point["blobs"][3], "502");
        assert_eq!(point["blobs"][8], "error");
    }
}
