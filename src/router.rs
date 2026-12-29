//! The gateway's routes, as `shamwari/gateway/src/index.ts` dispatches them.
//!
//! | Route                       | Handler                                  |
//! | --------------------------- | ---------------------------------------- |
//! | `GET /health` (any method)  | here                                     |
//! | `GET /ready`                | [`crate::ready::handle_ready`]           |
//! | `GET /v1/mcp`               | [`crate::mcp::handle_list`]              |
//! | `POST /v1/mcp`              | [`crate::mcp::handle_call`]              |
//! | `/v1/conversations…` (any)  | [`crate::saved_chats::handle`]           |
//! | `GET /v1/usage`             | [`crate::allowance::handle_usage`]       |
//! | `GET /v1/profile/missing`   | [`crate::profile::missing_from_profile`] |
//! | `POST /v1/projects/repositories` | [`crate::repositories::describe_repository`] |
//! | `POST /v1/projects/github/…` | [`crate::repositories::github_account`] |
//! | `GET /v1/models`            | [`crate::gateway::handle_models`]        |
//! | `POST /v1/ground/context`   | [`crate::gateway::handle_ground_context`] |
//! | `POST /v1/channels/sms`     | [`crate::gateway::handle_sms`]           |
//! | `POST /v1/channels/ussd`    | [`crate::gateway::handle_ussd`]          |
//! | `POST /v1/responses`        | [`crate::gateway::handle_open_responses`] |
//! | `POST /v1/chat/completions` | [`crate::gateway::handle_chat`]          |
//!
//! Anything else is `404 {"error":"not_found"}`.
//!
//! Three layers, as in TypeScript:
//!
//! - [`dispatch_to`] is the TypeScript `worker.fetch`: the routes, no CORS, and
//!   an `Err` for an exception that escaped a handler. The channels and
//!   `/v1/responses` call it in-process for the chat path.
//! - [`route`] answers such an `Err` `500 internal_error` with the cleaned
//!   reason (the `try/catch` of the exported `fetch`).
//! - [`serve`] is the exported `fetch`: a CORS preflight answers early, and
//!   CORS wraps every other response from outside, so a browser sees it on
//!   errors, the 500 included.

use crate::auth::{auth_failure, authenticate, AuthResult};
use crate::config::Config;
use crate::failure::{console, from_error, public_reasons, FailureStep};
use crate::gateway::Handled;
use crate::http::{Req, Resp};
use crate::metrics::Metered;
use crate::platform::Platform;
use crate::saved_chats::is_saved_chats_path;
use crate::sse::{Collect, Out};
use serde_json::json;
use std::future::Future;
use std::pin::Pin;

/// The version `/health` reports. Keep in step with Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// A boxed future, so the chat path can be re-entered from inside a handler
/// (`/v1/responses` and the channels call [`dispatch`] again).
pub type Dispatched<'a> = Pin<Box<dyn Future<Output = Handled> + 'a>>;

fn health(cfg: &Config) -> Resp {
    Resp::json(
        &json!({
            "ok": true,
            "service": "shamwari-gateway",
            "version": VERSION,
            "mind": cfg.mind_available(),
            "commit": cfg.get(&cfg.commit),
            "runtime": "rust",
        }),
        200,
    )
}

/// [`dispatch_to`] for a caller that wants the whole answer at once: a
/// streamed one comes back as one body.
pub fn dispatch<'a, P: Platform>(p: &'a P, cfg: &'a Config, req: Req) -> Dispatched<'a> {
    Box::pin(async move {
        let out = Collect::default();
        let res = dispatch_to(p, cfg, req, &out).await?;
        Ok(out.take().unwrap_or(res))
    })
}

/// The routes without CORS (the TypeScript `worker.fetch`). The two routes that
/// can stream write to `out`; when they do, what they return is not the answer.
pub fn dispatch_to<'a, P: Platform>(
    p: &'a P,
    cfg: &'a Config,
    req: Req,
    out: &'a dyn Out,
) -> Dispatched<'a> {
    Box::pin(async move {
        use crate::gateway as g;
        use crate::repositories as r;
        let path = req.path();
        match (req.method.as_str(), path.as_str()) {
            (_, "/health") => Ok(health(cfg)),
            ("GET", "/ready") => Ok(crate::ready::handle_ready(p).await),
            (_, path) if is_saved_chats_path(path) => Ok(match authenticate(p, cfg, &req).await {
                AuthResult::Ok(auth) => crate::saved_chats::handle(p, cfg, &req, &auth).await,
                failed => auth_failure(&failed),
            }),
            (method @ ("GET" | "POST"), "/v1/mcp") => Ok(match authenticate(p, cfg, &req).await {
                AuthResult::Ok(auth) if method == "GET" => {
                    crate::mcp::handle_list(p, &req, &auth).await
                }
                AuthResult::Ok(auth) => crate::mcp::handle_call(p, &req, &auth).await,
                failed => auth_failure(&failed),
            }),
            ("GET", "/v1/usage") => Ok(match authenticate(p, cfg, &req).await {
                AuthResult::Ok(auth) => crate::allowance::handle_usage(p, cfg, &req, &auth).await,
                failed => auth_failure(&failed),
            }),
            ("GET", crate::profile::PROFILE_PATH) => Ok(match authenticate(p, cfg, &req).await {
                AuthResult::Ok(auth) => {
                    let sign_in = crate::auth::person_session_token(&req, &auth);
                    crate::profile::missing_from_profile(p, cfg, sign_in.as_deref()).await
                }
                failed => auth_failure(&failed),
            }),
            ("POST", path) if path == r::REPOSITORIES_PATH || r::github_action(path).is_some() => {
                Ok(match authenticate(p, cfg, &req).await {
                    AuthResult::Ok(auth) => match r::github_action(path) {
                        Some(action) => r::github_account(p, &req, &auth, action).await,
                        None => r::describe_repository(p, &req, &auth).await,
                    },
                    failed => auth_failure(&failed),
                })
            }
            ("GET", "/v1/models") => g::handle_models(p, cfg, &req).await,
            ("POST", "/v1/ground/context") => g::handle_ground_context(p, cfg, &req).await,
            ("POST", "/v1/channels/sms") => g::handle_sms(p, cfg, &req).await,
            ("POST", "/v1/channels/ussd") => g::handle_ussd(p, cfg, &req).await,
            ("POST", "/v1/responses") => g::handle_open_responses(p, cfg, &req, out).await,
            ("POST", "/v1/chat/completions") => g::handle_chat(p, cfg, &req, out).await,
            _ => Ok(Resp::json(&json!({ "error": "not_found" }), 404)),
        }
    })
}

/// The answer to an exception that escaped a handler: readable, with the
/// cleaned reason, never an opaque network failure.
pub fn internal_error(e: &str) -> Resp {
    console::error(&format!("unhandled error {e}"));
    Resp::json(
        &json!({
            "error": "internal_error",
            "reasons": public_reasons(&[from_error(FailureStep::Worker, e)]),
        }),
        500,
    )
}

/// [`dispatch`], with an escaped exception answered `500 internal_error`.
pub async fn route<P: Platform>(p: &P, cfg: &Config, req: Req, out: &dyn Out) -> Resp {
    match dispatch_to(p, cfg, req, out).await {
        Ok(r) => r,
        Err(e) => internal_error(&e),
    }
}

/// The CORS headers on the head of a streamed answer.
struct CorsOut<'a> {
    cfg: &'a Config,
    req: &'a Req,
    out: &'a dyn Out,
}

impl Out for CorsOut<'_> {
    fn start(&self, head: Resp) {
        self.out
            .start(crate::cors::with_cors(self.cfg, self.req, head));
    }
    fn send(&self, events: &str) -> bool {
        self.out.send(events)
    }
    fn end(&self) {
        self.out.end();
    }
}

/// The Worker's fetch handler: a CORS preflight answers early, and every other
/// response carries the CORS headers and is measured (the TypeScript `export
/// default`). An answer that did not stream goes to `answer`, before it is
/// measured: a metric never delays a caller.
pub async fn serve<P: Platform>(
    p: &P,
    cfg: &Config,
    req: Req,
    out: &dyn Out,
    answer: impl FnOnce(Resp),
) {
    if let Some(early) = crate::cors::preflight(cfg, &req) {
        return answer(early);
    }
    if !cfg.metrics_binding {
        return answer(answered(p, cfg, req, out).await);
    }
    let metered = Metered::new(p, out, req.path());
    let res = answered(p, cfg, req, &metered).await;
    let ttfb_ms = metered.answered();
    answer(res.clone());
    metered.record(&res, ttfb_ms).await;
}

/// The routes, with CORS around them. When `out` was started, the answer went
/// there and what this returns is unused.
async fn answered<P: Platform>(p: &P, cfg: &Config, req: Req, out: &dyn Out) -> Resp {
    let with_cors = CorsOut {
        cfg,
        req: &req,
        out,
    };
    let res = route(p, cfg, req.clone(), &with_cors).await;
    crate::cors::with_cors(cfg, &req, res)
}

/// [`serve`], with the whole answer at once, a streamed one as one body.
pub async fn handle<P: Platform>(p: &P, cfg: &Config, req: Req) -> Resp {
    let out = Collect::default();
    let mut res = None;
    serve(p, cfg, req, &out, |r| res = Some(r)).await;
    let streamed = out.take();
    streamed
        .or(res)
        .unwrap_or_else(|| internal_error("no answer"))
}
