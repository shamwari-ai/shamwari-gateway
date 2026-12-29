//! Port of `shamwari/gateway/src/mcp.ts`: `/v1/mcp`, the gateway's side of
//! plugins (shamwari-ai/shamwari#436).
//!
//! The plugins themselves are in a Worker of their own (`shamwari-plugins`):
//! the list of servers and tools, the rate limit, and every call to a server.
//! The gateway keeps three jobs, and they come before the call: who the caller
//! is, the size of what they sent, and the check that tool arguments do not
//! hold the person's own information (Rule 1). When the plugins Worker is
//! down, `/v1/mcp` says so and nothing else stops.

use crate::auth::person_session_token;
use crate::http::{Req, Resp};
use crate::modules::{from_module, unavailable};
use crate::personal::needs_own_information;
use crate::platform::Platform;
use crate::types::AuthContext;
use crate::workos::WORKOS_KEY_TYPE;
use serde_json::{json, Map, Value};

/// The service binding of the `shamwari-plugins` Worker (`wrangler.toml`).
pub const PLUGINS_BINDING: &str = "PLUGINS";
pub const MCP_MAX_BODY: usize = 32_768;
/// A server has 8 seconds to answer the plugins Worker; this leaves room for
/// that and the hop.
const PLUGINS_TIMEOUT_MS: u32 = 10_000;

/// Who is calling, worked out here. The plugins Worker reads no header: it
/// takes this as it is. `token` is the signed-in person's own Mukoko token,
/// never an API key.
fn plugin_caller(req: &Req, auth: &AuthContext) -> Value {
    let person = auth.owner_person_id.as_deref().filter(|p| !p.is_empty());
    let mut caller = json!({
        "id": person.unwrap_or(&auth.api_key_id),
        "signedIn": auth.key_type == WORKOS_KEY_TYPE,
    });
    if let Some(token) = person_session_token(req, auth) {
        caller["token"] = json!(token);
    }
    caller
}

fn private(body: &Value, status: u16) -> Resp {
    let mut res = Resp::json(body, status);
    res.set_header("cache-control", "private, no-store");
    res
}

async fn ask<P: Platform>(p: &P, method: &str, args: &[Value]) -> Resp {
    let got = from_module(
        p,
        "plugins",
        PLUGINS_BINDING,
        method,
        args,
        PLUGINS_TIMEOUT_MS,
    )
    .await;
    let status = got
        .as_ref()
        .and_then(|g| g["status"].as_u64())
        .filter(|s| (200..=599).contains(s));
    let (Some(got), Some(status)) = (got, status) else {
        let mut res = private(&unavailable("plugins"), 503);
        res.set_header("retry-after", "5");
        return res;
    };
    let nothing = json!({});
    let body = got.get("body").filter(|b| !b.is_null()).unwrap_or(&nothing);
    let mut res = private(body, status as u16);
    if let Some(wait) = got["retryAfter"].as_u64().filter(|w| *w > 0) {
        res.set_header("retry-after", &wait.to_string());
    }
    res
}

pub async fn handle_list<P: Platform>(p: &P, req: &Req, auth: &AuthContext) -> Resp {
    ask(p, "list", &[plugin_caller(req, auth)]).await
}

pub async fn handle_call<P: Platform>(p: &P, req: &Req, auth: &AuthContext) -> Resp {
    // The size of what was sent, whatever Content-Length says.
    let said = req
        .header("content-length")
        .and_then(|l| l.trim().parse::<u64>().ok())
        .unwrap_or(0);
    if said > MCP_MAX_BODY as u64 || req.body.len() > MCP_MAX_BODY {
        return private(&json!({ "error": "payload_too_large" }), 413);
    }
    let Ok(envelope) = serde_json::from_str::<Map<String, Value>>(&req.body) else {
        return private(&json!({ "error": "invalid_json" }), 400);
    };

    // Rule 1, before anything leaves this Worker. It covers the whole of
    // `params`, whatever the method, so a field the plugins Worker would drop
    // is refused here too.
    let params = envelope.get("params").filter(|v| !v.is_null());
    if params.is_some_and(|v| needs_own_information(&v.to_string())) {
        let id = envelope
            .get("id")
            .filter(|i| i.is_string() || i.is_number())
            .cloned()
            .unwrap_or(Value::Null);
        return private(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32000, "message": "own_information_not_sent" },
            }),
            409,
        );
    }

    // Only the four fields of a call go on. Anything else a caller adds stays here.
    let call: Map<String, Value> = ["server", "id", "method", "params"]
        .into_iter()
        .filter_map(|k| envelope.get(k).map(|v| (k.to_owned(), v.clone())))
        .collect();
    ask(p, "call", &[plugin_caller(req, auth), Value::Object(call)]).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::testing::{block_on, FakePlatform};

    const JWT: &str = "header.payload.sig";

    fn key() -> AuthContext {
        AuthContext {
            api_key_id: "k1".into(),
            owner_entity_id: "e1".into(),
            owner_person_id: None,
            key_type: "standard".into(),
            tier: "community".into(),
            monthly_token_cap: 100_000,
            scopes: None,
            capabilities: None,
            training_consent: None,
        }
    }

    fn person() -> AuthContext {
        AuthContext {
            api_key_id: "workos:p1".into(),
            owner_person_id: Some("p1".into()),
            key_type: WORKOS_KEY_TYPE.into(),
            ..key()
        }
    }

    fn post_raw(body: &str) -> Req {
        Req {
            method: "POST".into(),
            url: "https://gw.example/v1/mcp".into(),
            headers: vec![("authorization".into(), format!("Bearer {JWT}"))],
            body: body.into(),
        }
    }

    fn post(body: Value) -> Req {
        post_raw(&body.to_string())
    }

    fn plugins(answer: Value) -> FakePlatform {
        let p = FakePlatform::new();
        p.on_call(move |_, _| Some(Ok(answer.clone())));
        p
    }

    fn fine() -> FakePlatform {
        plugins(json!({ "status": 200, "body": { "ok": true } }))
    }

    fn search(arguments: Value) -> Value {
        json!({ "name": "kweli_search_places", "arguments": arguments })
    }

    #[test]
    fn passes_a_signed_in_person_with_their_own_token_and_a_key_holder_with_none() {
        let req = post(json!({}));
        assert_eq!(
            plugin_caller(&req, &person()),
            json!({ "id": "p1", "signedIn": true, "token": JWT })
        );
        assert_eq!(
            plugin_caller(&req, &key()),
            json!({ "id": "k1", "signedIn": false })
        );
    }

    #[test]
    fn gives_the_plugins_worker_the_caller_and_only_the_four_fields_of_a_call() {
        let p = fine();
        let params = search(json!({ "query": "Harare" }));
        let res = block_on(handle_call(
            &p,
            &post(json!({
                "server": "kweli", "id": 7, "method": "tools/call", "params": params,
                "extra": "x", "caller": { "id": "someone-else", "signedIn": true },
            })),
            &key(),
        ));
        assert_eq!(res.status, 200);
        assert_eq!(
            *p.calls.borrow(),
            [(
                "PLUGINS.call".to_owned(),
                vec![
                    json!({ "id": "k1", "signedIn": false }),
                    json!({ "server": "kweli", "id": 7, "method": "tools/call", "params": params }),
                ]
            )]
        );
    }

    #[test]
    fn limits_the_actual_body_size_without_trusting_content_length() {
        let p = fine();
        // 20,000 characters, 40,000 bytes.
        let big = post(json!({ "params": search(json!({ "query": "é".repeat(20_000) })) }));
        assert_eq!(block_on(handle_call(&p, &big, &key())).status, 413);
        let mut said = post(json!({}));
        said.headers.push(("content-length".into(), "32769".into()));
        assert_eq!(block_on(handle_call(&p, &said, &key())).status, 413);
        assert!(p.calls.borrow().is_empty());
    }

    #[test]
    fn refuses_a_body_that_is_not_one_json_object() {
        let p = fine();
        for bad in ["not json", "", "null", "7", r#"[{"server":"kweli"}]"#] {
            let res = block_on(handle_call(&p, &post_raw(bad), &key()));
            assert_eq!(res.status, 400, "{bad:?}");
            assert_eq!(res.body_json(), json!({ "error": "invalid_json" }));
        }
        assert!(p.calls.borrow().is_empty());
    }

    #[test]
    fn refuses_the_persons_own_information_anywhere_in_the_parameters() {
        let p = fine();
        for params in [
            search(json!({ "query": "my payslip" })),
            json!({ "name": "x", "arguments": {}, "_meta": { "note": "my payslip" } }),
        ] {
            let res = block_on(handle_call(
                &p,
                &post(
                    json!({ "server": "kweli", "id": 3, "method": "tools/call", "params": params }),
                ),
                &key(),
            ));
            assert_eq!(res.status, 409);
            assert_eq!(
                res.body_json(),
                json!({ "jsonrpc": "2.0", "id": 3, "error": { "code": -32000, "message": "own_information_not_sent" } })
            );
        }
        assert!(p.calls.borrow().is_empty());
    }

    #[test]
    fn passes_on_the_status_the_body_and_the_wait_and_marks_the_answer_private() {
        let p = plugins(
            json!({ "status": 429, "body": { "error": "rate_limited" }, "retryAfter": 17 }),
        );
        let limited = block_on(handle_list(&p, &post(json!({})), &key()));
        assert_eq!(limited.status, 429);
        assert_eq!(limited.header("retry-after"), Some("17"));
        assert_eq!(limited.body_json(), json!({ "error": "rate_limited" }));
        // One MCP server being down is that server's problem, said as such.
        let body = json!({ "error": "mcp_unavailable", "server": "news" });
        let p = plugins(json!({ "status": 502, "body": body }));
        let down = block_on(handle_call(&p, &post(json!({ "server": "news" })), &key()));
        assert_eq!((down.status, down.body_json()), (502, body));
        assert_eq!(down.header("cache-control"), Some("private, no-store"));
    }

    #[test]
    fn answers_503_for_plugins_alone_when_missing_throwing_or_answering_nonsense() {
        let throws = FakePlatform::new();
        throws.on_call(|_, _| Some(Err("boom".into())));
        for p in [
            FakePlatform::new(), // no such binding
            throws,
            plugins(json!({ "status": 0, "body": null })),
            plugins(json!({ "status": "200" })),
            plugins(Value::Null),
        ] {
            let res = block_on(handle_list(&p, &post(json!({})), &key()));
            assert_eq!(res.status, 503);
            assert_eq!(res.header("retry-after"), Some("5"));
            assert_eq!(
                res.body_json(),
                json!({ "error": "module_unavailable", "module": "plugins", "retry": true })
            );
        }
    }

    #[test]
    fn is_401_without_a_key_and_the_plugins_worker_is_not_asked() {
        for method in ["GET", "POST"] {
            let p = fine();
            let req = Req {
                method: method.into(),
                url: "https://api.shamwari.ai/v1/mcp".into(),
                ..Default::default()
            };
            let res = block_on(crate::router::handle(&p, &Config::default(), req));
            assert_eq!(res.status, 401);
            assert!(p.calls.borrow().is_empty());
            assert!(p.requests.borrow().is_empty());
        }
    }
}
