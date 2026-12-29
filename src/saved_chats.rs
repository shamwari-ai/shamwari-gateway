//! Port of `shamwari/gateway/src/saved-chats.ts`: the front door of a signed-in
//! person's saved chats (shamwari-ai/shamwari#179).
//!
//! The chats are the `shamwari-chats` Worker's. This checks who is asking and
//! whether it is on for them, and passes the request on with their own
//! sign-in. When that Worker is slow or down, saving answers 503 and
//! everything else goes on.

use crate::auth::{js_trim, person_session_token, sha256_hex};
use crate::config::Config;
use crate::http::{Req, Resp};
use crate::modules::module_response;
use crate::platform::{HttpRequest, Platform};
use crate::types::AuthContext;
use serde_json::json;

pub const SAVED_CHATS_PATH: &str = "/v1/conversations";
/// The service binding of the `shamwari-chats` Worker (`wrangler.toml`).
pub const CHATS_BINDING: &str = "CHATS";
/// A little longer than that Worker waits itself, so its own answer comes first.
const TIMEOUT_MS: u32 = 12_000;

pub fn is_saved_chats_path(path: &str) -> bool {
    path.strip_prefix(SAVED_CHATS_PATH)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// Off unless `SAVED_CHATS` says otherwise: "on", or a list of `sha256:` of
/// the person ids it is on for.
pub fn saved_chats_on(cfg: &Config, person: &str) -> bool {
    let setting = js_trim(cfg.saved_chats.as_deref().unwrap_or(""));
    if setting == "on" {
        return true;
    }
    if !setting.contains("sha256:") {
        return false;
    }
    let mine = format!("sha256:{}", sha256_hex(person));
    setting.split(',').any(|s| js_trim(s) == mine)
}

pub async fn handle<P: Platform>(p: &P, cfg: &Config, req: &Req, auth: &AuthContext) -> Resp {
    let sign_in =
        person_session_token(req, auth).filter(|_| saved_chats_on(cfg, &auth.owner_entity_id));
    // An API key is not a person, and to anyone it is not on for, it is not
    // there. The app tells this 404 from the account's own: this one says
    // nothing about a chat, so a deletion that is waiting goes on waiting.
    let Some(sign_in) = sign_in else {
        let mut res = Resp::json_compact(&json!({ "error": "saved_chats_off" }), 404);
        res.set_header("cache-control", "no-store");
        return res;
    };
    let address = url::Url::parse(&req.url)
        .map(|u| u[url::Position::BeforePath..url::Position::AfterQuery].to_owned())
        .unwrap_or_else(|_| SAVED_CHATS_PATH.to_owned());
    // The sign-in and the body, and nothing else the browser sent.
    let mut headers = vec![("authorization".to_owned(), format!("Bearer {sign_in}"))];
    let body = (!req.body.is_empty()).then(|| req.body.clone());
    if let Some(b) = &body {
        headers.push(("content-length".to_owned(), b.len().to_string()));
    }
    let got = p
        .fetch_service(
            CHATS_BINDING,
            HttpRequest {
                method: req.method.clone(),
                url: format!("https://chats.internal{address}"),
                headers,
                body,
                timeout_ms: Some(TIMEOUT_MS),
            },
        )
        .await;
    module_response("chats", got)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{block_on, FakePlatform};
    use crate::workos::WORKOS_KEY_TYPE;

    const ID: &str = "0198d2f0-6c1a-7b00-8000-0000000c0001";
    const EXCHANGE: &str = r#"{"after":0,"messages":[{"role":"user","text":"q é"}]}"#;

    fn who(key_type: &str) -> AuthContext {
        AuthContext {
            api_key_id: "k".into(),
            owner_entity_id: "p-ada".into(),
            owner_person_id: Some("p-ada".into()),
            key_type: key_type.into(),
            tier: "community".into(),
            monthly_token_cap: 1,
            scopes: None,
            capabilities: None,
            training_consent: None,
        }
    }

    fn setting(v: &str) -> Config {
        Config {
            saved_chats: Some(v.into()),
            ..Default::default()
        }
    }

    fn ask(
        p: &FakePlatform,
        cfg: &Config,
        key_type: &str,
        method: &str,
        rest: &str,
        b: &str,
    ) -> Resp {
        let req = Req {
            method: method.into(),
            url: format!("https://gw.example/v1/conversations{rest}"),
            headers: vec![
                ("authorization".into(), "Bearer their-sign-in".into()),
                ("x-shamwari-person".into(), "p-ben".into()),
            ],
            body: b.into(),
        };
        block_on(handle(p, cfg, &req, &who(key_type)))
    }

    #[test]
    fn passes_on_the_sign_in_the_address_and_the_body_and_nothing_that_names_anyone() {
        let p = FakePlatform::new();
        p.on("https://chats.internal/", 200, r#"{"conversations":[]}"#);
        let on = setting("on");
        assert_eq!(
            ask(&p, &on, WORKOS_KEY_TYPE, "GET", "?limit=50", "").status,
            200
        );
        let post = ask(
            &p,
            &on,
            WORKOS_KEY_TYPE,
            "POST",
            &format!("/{ID}/messages"),
            EXCHANGE,
        );
        assert_eq!(post.status, 200);
        let asked = p.requests.borrow();
        assert_eq!(*p.services.borrow(), [CHATS_BINDING, CHATS_BINDING]);
        assert_eq!(
            asked[0].url,
            "https://chats.internal/v1/conversations?limit=50"
        );
        assert_eq!(asked[0].body, None);
        assert_eq!(
            asked[1].url,
            format!("https://chats.internal/v1/conversations/{ID}/messages")
        );
        assert_eq!(asked[1].body.as_deref(), Some(EXCHANGE));
        for r in asked.iter() {
            let names: Vec<&str> = r.headers.iter().map(|(k, _)| k.as_str()).collect();
            assert!(names
                .iter()
                .all(|n| ["authorization", "content-length"].contains(n)));
            assert_eq!(r.headers[0].1, "Bearer their-sign-in");
        }
        // Bytes, not characters.
        assert_eq!(asked[1].headers[1].1, EXCHANGE.len().to_string());
    }

    #[test]
    fn is_off_until_it_is_turned_on_and_can_be_on_for_some_people_first() {
        let some = format!("sha256:{}", sha256_hex("p-ada"));
        assert!(!saved_chats_on(&Config::default(), "p-ada"));
        for off in ["", "off", "true", "sha256:", "p-ada"] {
            assert!(!saved_chats_on(&setting(off), "p-ada"), "{off:?}");
        }
        assert!(saved_chats_on(
            &setting(&format!("sha256:00, {some}")),
            "p-ada"
        ));
        assert!(!saved_chats_on(&setting(&some), "p-ben"));
        let p = FakePlatform::new();
        for (method, rest) in [("GET", ""), ("POST", "/x/messages"), ("DELETE", "")] {
            let res = ask(&p, &setting("off"), WORKOS_KEY_TYPE, method, rest, "");
            assert_eq!(res.status, 404);
            assert_eq!(res.body, r#"{"error":"saved_chats_off"}"#);
        }
        assert!(p.requests.borrow().is_empty());
    }

    #[test]
    fn is_for_people_not_for_api_keys() {
        let p = FakePlatform::new();
        assert_eq!(ask(&p, &setting("on"), "secret", "GET", "", "").status, 404);
        assert!(p.requests.borrow().is_empty());
    }

    #[test]
    fn answers_503_for_this_part_alone_when_it_is_down_or_not_there() {
        // No scripted answer is the same as no binding: the call fails.
        let gone = ask(
            &FakePlatform::new(),
            &setting("on"),
            WORKOS_KEY_TYPE,
            "GET",
            "",
            "",
        );
        assert_eq!(gone.status, 503);
        assert_eq!(gone.header("retry-after"), Some("5"));
        assert_eq!(
            gone.body,
            r#"{"error":"module_unavailable","module":"chats","retry":true}"#
        );
        // Its own 5xx says no more than that, and its wait is kept.
        let p = FakePlatform::new();
        p.on_fn(|_| {
            Some(Ok(crate::platform::HttpResponse {
                status: 500,
                headers: vec![("Retry-After".into(), "17".into())],
                body: "a chat's text".into(),
            }))
        });
        let failed = ask(&p, &setting("on"), WORKOS_KEY_TYPE, "GET", "", "");
        assert_eq!(
            (failed.status, failed.header("retry-after")),
            (503, Some("17"))
        );
        assert!(!failed.body.contains("chat's text"));
    }

    #[test]
    fn only_its_own_paths_are_its_own() {
        for yes in [
            "/v1/conversations",
            "/v1/conversations/",
            "/v1/conversations/x/messages",
        ] {
            assert!(is_saved_chats_path(yes), "{yes}");
        }
        for no in ["/v1/conversationsx", "/v1/conversation", "/conversations"] {
            assert!(!is_saved_chats_path(no), "{no}");
        }
    }

    #[test]
    fn asks_for_a_sign_in_first() {
        let p = FakePlatform::new();
        let req = Req {
            method: "GET".into(),
            url: format!("https://gw.example/v1/conversations/{ID}"),
            ..Default::default()
        };
        assert_eq!(
            block_on(crate::router::handle(&p, &setting("on"), req)).status,
            401
        );
        assert!(p.requests.borrow().is_empty());
    }
}
