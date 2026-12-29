//! Port of `shamwari/gateway/src/profile.ts`: `GET /v1/profile/missing`, which
//! details a signed-in person has still to give Mukoko, for the "Complete your
//! profile" row. `{"missing": ["family_name", "username"]}`, and an empty list
//! when there are none.
//!
//! The Servers API decides who may have an answer and answers for the person
//! whose sign-in this is, and for nobody else. No key goes with it: the
//! binding's `props` name this gateway (wrangler.toml). Only names of fields
//! come back, and only those are passed on. A 404 means there is nothing to
//! show this person. Nothing is kept or logged but the status.

use crate::config::Config;
use crate::failure::console;
use crate::http::Resp;
use crate::keys::{SERVERS_API_BINDING, SERVERS_API_BINDING_ORIGIN};
use crate::platform::{HttpRequest, Platform};
use serde_json::{json, Value};

pub const PROFILE_PATH: &str = "/v1/profile/missing";
const MISSING_PATH: &str = "/v1/identity/person/me/profile/missing";
const TIMEOUT_MS: u32 = 5_000;
const MOST_FIELDS: usize = 20;

/// A field's name, never a value: `^[a-z][a-z_]{0,39}$`.
fn is_field(name: &Value) -> bool {
    name.as_str().is_some_and(|n| {
        n.len() <= 40
            && n.starts_with(|c: char| c.is_ascii_lowercase())
            && n.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
    })
}

fn answer(body: Value, status: u16) -> Resp {
    let mut res = Resp::json_compact(&body, status);
    res.set_header("cache-control", "private, no-store");
    res
}

pub async fn missing_from_profile<P: Platform>(p: &P, cfg: &Config, sign_in: Option<&str>) -> Resp {
    let not_available = || answer(json!({ "error": "not_available" }), 404);
    let Some(sign_in) = sign_in.filter(|s| cfg.servers_api_binding && !s.is_empty()) else {
        return not_available();
    };
    let asked = HttpRequest {
        method: "GET".into(),
        url: format!("{SERVERS_API_BINDING_ORIGIN}{MISSING_PATH}"),
        headers: vec![("Authorization".into(), format!("Bearer {sign_in}"))],
        body: None,
        timeout_ms: Some(TIMEOUT_MS),
    };
    let why = match p.fetch_service(SERVERS_API_BINDING, asked).await {
        Ok(r) if r.ok() => match serde_json::from_str::<Value>(&r.body) {
            Ok(body) => {
                if let Some(Value::Array(missing)) = body.get("missing") {
                    if missing.len() <= MOST_FIELDS && missing.iter().all(is_field) {
                        return answer(json!({ "missing": missing }), 200);
                    }
                }
                "unknown answer".to_owned()
            }
            Err(_) => "not JSON".to_owned(),
        },
        Ok(r) if r.status == 404 => return not_available(),
        Ok(r) => r.status.to_string(),
        Err(_) => "error".to_owned(),
    };
    console::warn(&format!("profile not read {why}"));
    answer(json!({ "error": "profile_unavailable" }), 503)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Req;
    use crate::platform::HttpResponse;
    use crate::testing::{block_on, FakePlatform};

    fn read(
        sign_in: Option<&str>,
        reply: Result<(u16, &'static str), &'static str>,
    ) -> (FakePlatform, u16, Value) {
        let p = FakePlatform::new();
        p.on_fn(move |_| {
            Some(match reply {
                Ok((status, body)) => Ok(HttpResponse {
                    status,
                    headers: vec![],
                    body: body.into(),
                }),
                Err(e) => Err(e.into()),
            })
        });
        let cfg = Config {
            servers_api_binding: true,
            ..Default::default()
        };
        let res = block_on(missing_from_profile(&p, &cfg, sign_in));
        assert_eq!(res.header("cache-control"), Some("private, no-store"));
        (p, res.status, res.body_json())
    }

    #[test]
    fn asks_with_the_persons_own_sign_in_and_no_key_and_passes_on_the_names_alone() {
        let body = r#"{"missing":["family_name","birthdate"],"given_name":"Ada"}"#;
        let (p, status, got) = read(Some("their-sign-in"), Ok((200, body)));
        assert_eq!(status, 200);
        assert_eq!(got, json!({ "missing": ["family_name", "birthdate"] }));
        let asked = &p.requests.borrow()[0];
        assert!(asked
            .url
            .ends_with("/v1/identity/person/me/profile/missing"));
        assert_eq!(asked.method, "GET");
        let sign_in = ("Authorization".to_owned(), "Bearer their-sign-in".into());
        assert_eq!(asked.headers, [sign_in]);
    }

    #[test]
    fn says_so_when_nothing_is_missing() {
        let (_, status, got) = read(Some("s"), Ok((200, r#"{"missing":[]}"#)));
        assert_eq!((status, got), (200, json!({ "missing": [] })));
    }

    #[test]
    fn has_nothing_for_somebody_the_servers_api_does_not_answer_for_or_without_a_sign_in() {
        let none = json!({ "error": "not_available" });
        let (_, status, got) = read(Some("s"), Ok((404, "who they are")));
        assert_eq!((status, &got), (404, &none));
        for sign_in in [None, Some("")] {
            let (p, status, got) = read(sign_in, Ok((200, r#"{"missing":[]}"#)));
            assert_eq!((status, &got), (404, &none));
            assert!(p.requests.borrow().is_empty());
        }
        let p = FakePlatform::new();
        let res = block_on(missing_from_profile(&p, &Config::default(), Some("s")));
        assert_eq!(res.status, 404);
    }

    #[test]
    fn answers_503_and_logs_nothing_about_the_person_on_anything_else() {
        let long = r#"{"missing":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]}"#;
        for reply in [
            Ok((401, "Ada")),
            Ok((503, "Ada")),
            Err("Ada"),
            Ok((200, "<html>Ada")),
            Ok((200, "null")),
            Ok((200, r#"{"missing":"username"}"#)),
            Ok((200, r#"{"missing":["Ada Moyo"]}"#)),
            Ok((200, r#"{"missing":["_a"]}"#)),
            Ok((200, r#"{"missing":[""]}"#)),
            Ok((200, long)),
        ] {
            console::take();
            let (_, status, got) = read(Some("their-sign-in"), reply);
            assert_eq!(status, 503, "{reply:?}");
            assert_eq!(got, json!({ "error": "profile_unavailable" }));
            let logged = console::take().join("\n");
            assert!(logged.contains("profile not read"));
            assert!(!logged.contains("Ada") && !logged.contains("their-sign-in"));
        }
    }

    #[test]
    fn answers_the_apps_browser_and_asks_for_a_sign_in_first() {
        let p = FakePlatform::new();
        let req = Req {
            method: "GET".into(),
            url: format!("https://gw.example{PROFILE_PATH}"),
            headers: vec![("origin".into(), "https://shamwari.ai".into())],
            body: String::new(),
        };
        let cfg = Config {
            servers_api_binding: true,
            ..Default::default()
        };
        let res = block_on(crate::router::handle(&p, &cfg, req));
        assert_eq!(res.status, 401);
        let allowed = res.header("access-control-allow-origin");
        assert_eq!(allowed, Some("https://shamwari.ai"));
        assert!(p.requests.borrow().is_empty());
    }
}
