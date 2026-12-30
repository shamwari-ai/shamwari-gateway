//! `GET /v1/models` through the router: `test/models.test.ts`.

use super::world::*;
use crate::http::Req;
use crate::platform::HttpResponse;
use serde_json::json;

fn get(w: &World, headers: &[(&str, &str)], method: &str) -> crate::http::Resp {
    w.send(Req {
        method: method.into(),
        url: "https://gw.example/v1/models".into(),
        headers: headers
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), (*v).to_owned()))
            .collect(),
        body: String::new(),
    })
}

fn bearer() -> String {
    format!("Bearer {}", caller_token())
}

#[test]
fn answers_an_authenticated_caller_with_the_list() {
    let w = World::new();
    let r = get(&w, &[("authorization", &bearer())], "GET");
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-type"), Some("application/json"));
    assert_eq!(r.body_json(), crate::models::model_list(&w.cfg));
    assert!(
        r.body.contains("\n  \"object\": \"list\""),
        "pretty, as json()"
    );
}

#[test]
fn is_not_metered_no_rollup_and_no_key_service_call_when_the_key_is_cached() {
    let w = World::new();
    let r = get(&w, &[("authorization", &bearer())], "GET");
    assert_eq!(r.status, 200);
    assert!(w.requests().is_empty());
    assert!(w.sink().is_empty());
}

#[test]
fn refuses_a_missing_or_invalid_key_like_the_chat_endpoint() {
    let w = World::new();
    assert_eq!(get(&w, &[], "GET").status, 401);
    w.p.fake.kv.borrow_mut().insert(
        format!("auth:{}", crate::auth::sha256_hex(caller_token())),
        "\"invalid\"".into(),
    );
    let r = get(&w, &[("authorization", &bearer())], "GET");
    assert_eq!(r.status, 401);
    assert_eq!(r.body_json(), json!({ "error": "invalid_api_key" }));
}

#[test]
fn is_a_503_with_retry_after_when_keys_cannot_be_checked() {
    let w = World::new();
    w.p.fake.kv.borrow_mut().clear();
    w.p.fake.responders.borrow_mut().insert(
        0,
        Box::new(|_| Some(Err::<HttpResponse, _>("down".to_owned()))),
    );
    let r = get(&w, &[("authorization", &bearer())], "GET");
    assert_eq!(r.status, 503);
    assert_eq!(r.header("retry-after"), Some("5"));
    assert_eq!(r.body_json(), json!({ "error": "auth_unavailable" }));
}

#[test]
fn only_answers_get() {
    let w = World::new();
    for m in ["POST", "PUT", "DELETE"] {
        assert_eq!(
            get(&w, &[("authorization", &bearer())], m).status,
            404,
            "{m}"
        );
    }
}

#[test]
fn the_apps_model_picker_may_read_it() {
    let w = World::new();
    let r = get(&w, &[("authorization", &bearer()), ("origin", SITE)], "GET");
    assert_eq!(r.status, 200);
    assert_eq!(r.header("access-control-allow-origin"), Some(SITE));
}

const QWEN: &str = "@cf/qwen/qwen3.8-27b";

fn direct_world() -> World {
    let mut cfg = env();
    cfg.direct_chat_models = Some(QWEN.into());
    World::with(cfg)
}

#[test]
fn advertised_exact_model_routes_without_dynamic_route_or_substitution() {
    let w = direct_world();
    let r = get(&w, &[("authorization", &bearer())], "GET");
    assert!(r.body.contains(QWEN));
    let r = w.chat(
        "What is the capital of Zimbabwe?",
        json!({"model": QWEN, "reach": "r2"}),
    );
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body_json()["model"], QWEN);
    assert_eq!(r.body_json()["shamwari"]["model_substituted"], false);
    assert_eq!(w.completions().len(), 1);
    assert_eq!(w.completions()[0].1["model"], format!("workers-ai/{QWEN}"));
    assert_eq!(w.ai(), w.embeds());
}

#[test]
fn unknown_and_unconfigured_models_are_rejected_before_any_model_call() {
    let w = direct_world();
    for id in [
        "unknown/model",
        "@cf/deepseek-ai/deepseek-v4.1-flash-1214",
        "@cf/black-forest-labs/flux-2-klein-4b",
    ] {
        let r = w.chat("Hello", json!({"model":id}));
        assert_eq!(r.status, 400, "{}", r.body);
        assert_eq!(r.body_json()["error"], "invalid_model");
    }
    assert!(w.completions().is_empty());
    assert_eq!(w.ai(), 0);
    assert!(w.core().is_empty());
}

#[test]
fn explicit_choice_is_not_clamped_and_never_degrades_on_failure() {
    let w = direct_world();
    let r = w.chat("Hello", json!({"model":QWEN, "reach":"r0"}));
    assert_eq!(r.status, 400, "{}", r.body);
    assert_eq!(r.body_json()["error"], "model_not_available_for_reach");
    assert!(w.completions().is_empty());
    w.s.borrow_mut().gateway_fails = true;
    let r = w.chat("What is the capital of Zimbabwe?", json!({"model": QWEN}));
    assert_eq!(r.status, 503, "{}", r.body);
    assert_eq!(r.body_json()["error"], "inference_unavailable");
    assert_eq!(w.completions().len(), 1);
    assert_eq!(w.ai(), w.embeds());
    assert!(w.sink().is_empty());
}

#[test]
fn upstream_substitute_is_not_returned_as_a_user_selected_model() {
    let w = direct_world();
    w.s.borrow_mut().served = Some(("workers-ai".into(), "@cf/zai-org/glm-5.3".into()));
    let r = w.chat("What is the capital of Zimbabwe?", json!({"model": QWEN}));
    assert_eq!(r.status, 503, "{}", r.body);
    assert_eq!(w.ai(), w.embeds());
    assert!(w.sink().is_empty());
}

#[test]
fn exact_selection_does_not_bypass_personal_information_policy() {
    let w = direct_world();
    let r = w.chat("What is my salary?", json!({"model":QWEN}));
    assert_eq!(r.status, 409, "{}", r.body);
    assert_eq!(r.body_json()["error"], "scope_requires_local_inference");
    assert!(w.completions().is_empty());
    assert_eq!(w.ai(), 0);
}

#[test]
fn existing_automatic_aliases_keep_dynamic_routing() {
    let w = direct_world();
    for id in ["shamwari", "shamwari-economy", "shamwari-standard"] {
        let r = w.chat("Hello", json!({"model":id}));
        assert_eq!(r.status, 200, "{}", r.body);
    }
    assert_eq!(w.completions().len(), 3);
    assert!(w
        .completions()
        .iter()
        .all(|(_, r)| r["model"] == "dynamic/shamwari"));
}
