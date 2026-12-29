//! Port of `shamwari/gateway/src/ready.ts`: `GET /ready`, whether the service
//! that holds people's data answers too. Public, like `/health`: yes or no,
//! nothing else. The reason goes to the logs.

use crate::failure::console;
use crate::http::Resp;
use crate::keys::SERVERS_API_BINDING;
use crate::platform::{HttpRequest, Platform};
use serde_json::{json, Value};
use std::cell::Cell;

/// The Servers API's own readiness. It says yes only when its data store
/// answers. The host is ignored by a service binding.
const READY_URL: &str = "https://api.nyuchiservers.com/ready";
const TIMEOUT_MS: u32 = 5_000;
/// The route is public, so an answer is kept for a short time: calling it a
/// lot cannot turn into a lot of calls behind it.
const KEEP_MS: u64 = 10_000;

thread_local! {
    // Per isolate, as the TypeScript module-level `last`: (ready, at).
    static LAST: Cell<Option<(bool, u64)>> = const { Cell::new(None) };
}

/// Can people's plans, chats and usage be reached from here? Never fails.
async fn servers_api_ready<P: Platform>(p: &P) -> bool {
    let now = p.now_ms();
    if let Some((ready, at)) = LAST.get() {
        if now.saturating_sub(at) < KEEP_MS {
            return ready;
        }
    }
    // No Authorization header: the edge checks any it is given.
    let asked = p
        .fetch_service(
            SERVERS_API_BINDING,
            HttpRequest {
                method: "GET".into(),
                url: READY_URL.into(),
                timeout_ms: Some(TIMEOUT_MS),
                ..Default::default()
            },
        )
        .await;
    let ready = match asked {
        Ok(r) => {
            let ready = r.ok()
                && serde_json::from_str::<Value>(&r.body)
                    .is_ok_and(|b| b.get("status") == Some(&json!("ready")));
            if !ready {
                console::warn(&format!("servers api not ready {}", r.status));
            }
            ready
        }
        Err(_) => {
            console::warn("servers api not ready error");
            false
        }
    };
    LAST.set(Some((ready, now)));
    ready
}

pub async fn handle_ready<P: Platform>(p: &P) -> Resp {
    let (status, code) = if servers_api_ready(p).await {
        ("ready", 200)
    } else {
        ("not_ready", 503)
    };
    let mut res = Resp::json(&json!({ "status": status }), code);
    res.set_header("cache-control", "no-store");
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::http::Req;
    use crate::platform::HttpResponse;
    use crate::testing::{block_on, FakePlatform};

    fn get(p: &FakePlatform) -> Resp {
        let req = Req {
            method: "GET".into(),
            url: "https://api.shamwari.ai/ready".into(),
            headers: vec![("authorization".into(), "Bearer someone".into())],
            body: String::new(),
        };
        block_on(crate::router::handle(p, &Config::default(), req))
    }

    #[test]
    fn says_ready_when_the_servers_api_does_and_passes_no_sign_in_on() {
        LAST.set(None);
        let p = FakePlatform::new();
        p.on(READY_URL, 200, r#"{"status":"ready"}"#);
        let res = get(&p);
        assert_eq!(res.status, 200);
        assert_eq!(res.body_json(), json!({ "status": "ready" }));
        assert_eq!(res.header("cache-control"), Some("no-store"));
        assert_eq!(*p.services.borrow(), [SERVERS_API_BINDING]);
        assert!(p.requests.borrow()[0].headers.is_empty());
    }

    #[test]
    fn says_not_ready_and_not_why() {
        // An outage, a challenge page, another status, an empty answer, and
        // nothing answering (which is also what a missing binding gives).
        for bad in [
            Some((503, "database x is down")),
            Some((200, "<html>")),
            Some((200, r#"{"status":"starting"}"#)),
            Some((200, "null")),
            None,
        ] {
            LAST.set(None);
            let p = FakePlatform::new();
            if let Some((status, body)) = bad {
                p.on(READY_URL, status, body);
            }
            let res = get(&p);
            assert_eq!(res.status, 503, "{bad:?}");
            assert_eq!(res.body_json(), json!({ "status": "not_ready" }));
        }
    }

    #[test]
    fn asks_again_only_after_ten_seconds() {
        LAST.set(None);
        let p = FakePlatform::new();
        let up = std::rc::Rc::new(Cell::new(true));
        let state = up.clone();
        p.on_fn(move |_| {
            Some(Ok(HttpResponse {
                status: if state.get() { 200 } else { 503 },
                headers: vec![],
                body: r#"{"status":"ready"}"#.into(),
            }))
        });
        assert_eq!(get(&p).status, 200);
        up.set(false);
        assert_eq!(get(&p).status, 200);
        assert_eq!(p.requests.borrow().len(), 1);
        *p.now.borrow_mut() += KEEP_MS;
        assert_eq!(get(&p).status, 503);
    }
}
