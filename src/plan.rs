//! Port of `shamwari/gateway/src/plan.ts`: which global Mukoko plan a
//! signed-in person is on.
//!
//! The Servers API holds it, and answers for the person whose sign-in this is
//! and for nobody else. No key goes with it: the binding says which Worker is
//! asking.

use crate::failure::console;
use crate::keys::{SERVERS_API_BINDING, SERVERS_API_BINDING_ORIGIN};
use crate::platform::{HttpRequest, Platform};
use crate::types::AuthContext;
use serde::Serialize;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;

/// A plan whose amounts are in `data/usage-limits.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Plan {
    Free,
    Plus,
    Pro,
}

impl Plan {
    pub fn as_str(self) -> &'static str {
        match self {
            Plan::Free => "free",
            Plan::Plus => "plus",
            Plan::Pro => "pro",
        }
    }

    fn of(name: &str) -> Option<Plan> {
        [Plan::Free, Plan::Plus, Plan::Pro]
            .into_iter()
            .find(|p| p.as_str() == name)
    }
}

const PLAN_PATH: &str = "/v1/events/me/plan";
/// The wait is before the answer, so it is short.
const TIMEOUT_MS: u32 = 1_500;
const KEEP_MS: u64 = 10 * 60_000;
/// A plan that could not be read is asked for again after this long, not with
/// every question.
const RETRY_MS: u64 = 60_000;
/// Someone at a limit may have just moved to a bigger plan, so theirs is read
/// again once it is this old.
pub const RECHECK_MS: u64 = 15_000;
const MOST_KEPT: usize = 5_000;

/// What was read, and when.
type Held = (Option<Plan>, u64);

thread_local! {
    // Per isolate, by person. The sign-in itself is never kept.
    static HELD: RefCell<HashMap<String, Held>> = RefCell::default();
}

/// Forget every plan (tests).
pub fn reset_plans() {
    HELD.take();
}

/// The person's plan, or `None` when it is not known. Never fails.
///
/// `None` is not Free. A limit stops someone only when their plan is known, so
/// a paying member is never held to the Free amounts. A Custom plan is `None`
/// too: its amounts are agreed one by one, and none are written down here.
///
/// An answer is kept for ten minutes; `at_most` asks for one no older than that.
pub async fn plan_of<P: Platform>(
    p: &P,
    auth: &AuthContext,
    sign_in: Option<&str>,
    at_most: Option<u64>,
) -> Option<Plan> {
    let sign_in = sign_in?;
    let person = &auth.owner_entity_id;
    let now = p.now_ms();
    if let Some((plan, at)) = HELD.with_borrow(|h| h.get(person).copied()) {
        let keep = if plan.is_some() { KEEP_MS } else { RETRY_MS };
        if now.saturating_sub(at) < at_most.unwrap_or(KEEP_MS).min(keep) {
            return plan;
        }
    }
    let asked = p
        .fetch_service(
            SERVERS_API_BINDING,
            HttpRequest {
                method: "GET".into(),
                url: format!("{SERVERS_API_BINDING_ORIGIN}{PLAN_PATH}"),
                headers: vec![("Authorization".into(), format!("Bearer {sign_in}"))],
                body: None,
                timeout_ms: Some(TIMEOUT_MS),
            },
        )
        .await;
    let plan = match asked {
        Ok(r) if r.ok() => serde_json::from_str::<Value>(&r.body)
            .ok()
            .and_then(|b| Plan::of(b.get("plan")?.as_str()?)),
        Ok(r) => {
            // The status only: the body could say who was asked about.
            console::warn(&format!("plan not read {}", r.status));
            None
        }
        Err(_) => {
            console::warn("plan not read error");
            None
        }
    };
    HELD.with_borrow_mut(|h| {
        if h.len() >= MOST_KEPT && !h.contains_key(person) {
            let oldest = h.iter().min_by_key(|(_, (_, at))| *at);
            if let Some(oldest) = oldest.map(|(k, _)| k.clone()) {
                h.remove(&oldest);
            }
        }
        h.insert(person.clone(), (plan, now));
    });
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{block_on, FakePlatform};
    use crate::tests::world;

    fn person(id: &str) -> AuthContext {
        AuthContext {
            owner_entity_id: id.into(),
            ..world::auth()
        }
    }

    /// A Servers API whose answer can change.
    fn servers(status: u16, body: &str) -> FakePlatform {
        reset_plans();
        let p = FakePlatform::new();
        answer(&p, status, body);
        p
    }

    fn answer(p: &FakePlatform, status: u16, body: &str) {
        p.responders.borrow_mut().clear();
        p.on(SERVERS_API_BINDING_ORIGIN, status, body);
    }

    fn ask(p: &FakePlatform, id: &str, at_most: Option<u64>) -> Option<Plan> {
        block_on(plan_of(p, &person(id), Some("their-sign-in"), at_most))
    }

    #[test]
    fn asks_with_the_persons_own_sign_in_and_with_no_key() {
        let p = servers(200, r#"{"plan":"plus"}"#);
        assert_eq!(ask(&p, "a", None), Some(Plan::Plus));
        let asked = p.requests.borrow();
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].method, "GET");
        assert!(asked[0].url.ends_with("/v1/events/me/plan"));
        assert_eq!(
            asked[0].headers,
            [(
                "Authorization".to_owned(),
                "Bearer their-sign-in".to_owned()
            )]
        );
        assert_eq!(*p.services.borrow(), [SERVERS_API_BINDING]);
    }

    #[test]
    fn each_persons_answer_is_kept_apart_for_ten_minutes_or_less_when_asked() {
        let p = servers(200, r#"{"plan":"plus"}"#);
        ask(&p, "a", None);
        answer(&p, 200, r#"{"plan":"free"}"#);
        assert_eq!(ask(&p, "b", None), Some(Plan::Free));
        assert_eq!(ask(&p, "a", None), Some(Plan::Plus));
        assert_eq!(p.requests.borrow().len(), 2);
        *p.now.borrow_mut() += RECHECK_MS;
        assert_eq!(ask(&p, "a", None), Some(Plan::Plus));
        assert_eq!(ask(&p, "a", Some(RECHECK_MS)), Some(Plan::Free));
        answer(&p, 200, r#"{"plan":"pro"}"#);
        *p.now.borrow_mut() += KEEP_MS;
        assert_eq!(ask(&p, "a", None), Some(Plan::Pro));
    }

    #[test]
    fn not_known_is_never_free_and_is_asked_again_after_a_minute() {
        for (status, body) in [
            (401, "no"),
            (503, "no"),
            (200, "<html>"),
            (200, r#"{"plan":"custom"}"#),
            (200, "null"),
            (0, ""),
        ] {
            let p = servers(status, body);
            if status == 0 {
                p.responders.borrow_mut().clear(); // nothing answers
            }
            assert_eq!(ask(&p, "a", None), None, "{body}");
            answer(&p, 200, r#"{"plan":"pro"}"#);
            assert_eq!(ask(&p, "a", None), None);
            assert_eq!(p.requests.borrow().len(), 1);
            *p.now.borrow_mut() += RETRY_MS;
            assert_eq!(ask(&p, "a", None), Some(Plan::Pro));
        }
    }

    #[test]
    fn asks_nobody_without_a_sign_in() {
        let p = servers(200, r#"{"plan":"pro"}"#);
        assert_eq!(block_on(plan_of(&p, &person("a"), None, None)), None);
        assert!(p.requests.borrow().is_empty());
    }
}
