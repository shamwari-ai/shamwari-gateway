//! Port of `shamwari/gateway/src/modules.ts`: how the gateway calls a module, a
//! Worker of its own behind a service binding.
//!
//! A module that throws, hangs or is not deployed costs its own part of the
//! page and nothing else. Who the person is goes in as an argument of the
//! call, decided here first: the caller's own headers are never forwarded for
//! a module to trust. The Rule 1 check also comes before the call, not inside
//! the module.

use crate::failure::console;
use crate::http::Resp;
use crate::platform::{HttpResponse, Platform};
use serde_json::{json, Value};

const RETRY_AFTER_S: &str = "5";

/// Only the kind of failure is logged: an error's text could repeat what was sent.
fn down(module: &str, why: &str) {
    console::error(&format!("module unavailable: module={module} why={why}"));
}

/// The platform's own words for a deadline that passed (`worker_entry`).
fn why(error: &str) -> &'static str {
    if error == "timeout" || error.ends_with(" timed out") {
        "timeout"
    } else {
        "error"
    }
}

pub fn unavailable(module: &str) -> Value {
    json!({ "error": "module_unavailable", "module": module, "retry": true })
}

/// For a page's own request: the module's answer, whole, or a 503 with
/// `Retry-After` that names the module. A 5xx from the module becomes that
/// same 503, without its body.
pub fn module_response(module: &str, got: Result<HttpResponse, String>) -> Resp {
    let wait = match got {
        Ok(r) if r.status < 500 => {
            // The runtime writes these two for the body it sends.
            let headers = r.headers.into_iter().filter(|(k, _)| {
                !k.eq_ignore_ascii_case("content-length")
                    && !k.eq_ignore_ascii_case("content-encoding")
            });
            return Resp {
                status: r.status,
                headers: headers.collect(),
                body: r.body,
            };
        }
        Ok(r) => {
            down(module, &format!("status_{}", r.status));
            r.header("retry-after")
                .filter(|w| (1..=4).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_digit()))
                .map(str::to_owned)
        }
        Err(e) => {
            down(module, why(&e));
            None
        }
    };
    let mut res = Resp::json_compact(&unavailable(module), 503);
    res.set_header("retry-after", wait.as_deref().unwrap_or(RETRY_AFTER_S));
    res
}

/// What a module gave, or `None` to carry on without it (`fromModule`).
pub(crate) fn settled<T>(module: &str, got: Result<T, String>) -> Option<T> {
    got.inspect_err(|e| down(module, why(e))).ok()
}

/// A typed call of a module: what it gave, or `None` to carry on.
pub async fn from_module<P: Platform>(
    p: &P,
    module: &str,
    binding: &str,
    method: &str,
    args: &[Value],
    timeout_ms: u32,
) -> Option<Value> {
    settled(
        module,
        p.call_service(binding, method, args, timeout_ms).await,
    )
}
