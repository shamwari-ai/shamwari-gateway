//! Port of `shamwari/gateway/src/allowance.ts`: how much Shamwari a signed-in
//! person has used, and how much their plan includes.
//!
//! Three windows run side by side: seven hours, a week and a month. The
//! amounts are in `data/usage-limits.json`, per global Mukoko plan. The
//! running totals live in one Durable Object per person ([`count_or_read`],
//! exported by `worker_entry` as `PersonUsage`), because a limit needs one
//! place that sees every request: the usage events on the queue are the
//! durable record and arrive too late to stop anything.
//!
//! What is kept is counts only: tokens and answers, by window and by model.
//! Never a question, an answer, an id or an email. The object is addressed by
//! a one-way hash of the person id and does not store it.

use crate::ai_gateway::InferenceResult;
use crate::auth::person_session_token;
use crate::config::Config;
use crate::failure::console;
use crate::http::{Req, Resp};
use crate::lang::js;
use crate::plan::{plan_of, Plan, RECHECK_MS};
use crate::platform::{within, HttpRequest, HttpResponse, Platform};
use crate::sink::{civil_from_days, iso_timestamp};
use crate::types::{AuthContext, Message};
use crate::workos::WORKOS_KEY_TYPE;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::LazyLock;

/// The Durable Object binding with one counter per person.
pub const PERSON_USAGE_BINDING: &str = "PERSON_USAGE";
/// The Analytics Engine dataset that counts how often a limit is reached.
const LIMITS_DATASET: &str = "LIMITS";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    SevenHours,
    Week,
    Month,
}

pub const WINDOWS: [Window; 3] = [Window::SevenHours, Window::Week, Window::Month];

impl Window {
    fn as_str(self) -> &'static str {
        match self {
            Window::SevenHours => "seven_hours",
            Window::Week => "week",
            Window::Month => "month",
        }
    }
}

const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;
/// Weeks and months turn over at midnight in Harare: Central Africa Time,
/// UTC+2, no summer time.
const CAT: i64 = 2 * HOUR;
/// The longest `Retry-After` sent. A month can be further off than a client
/// timer can count, and an overflowing timer fires at once. `resets_at` is
/// exact.
const RETRY_AFTER_MAX_S: i64 = 86_400;
const COUNTER_TIMEOUT_MS: u32 = 2_000;
/// Kept this long after the month they belong to, then deleted if the person
/// has not come back.
const KEEP_AFTER_MONTH_MS: i64 = 7 * DAY;
const MODEL_NAME_MAX: usize = 120;

/// `data/usage-limits.json`: the amounts of each plan, and whose whole chat is
/// remembered (`memory.rs`).
pub(crate) static LIMITS: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/usage-limits.json")).expect("usage-limits.json")
});

/// How many tokens `plan` includes in `window`.
pub fn limit(plan: Plan, window: Window) -> u64 {
    LIMITS["plans"][plan.as_str()][window.as_str()]
        .as_u64()
        .expect("every plan has an amount for every window")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counter {
    /// When this window opened, in milliseconds since the epoch.
    pub start: i64,
    pub tokens: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelUse {
    pub answers: u64,
    pub tokens: u64,
}

/// What a person's object stores, in the shape the TypeScript one stores it:
/// at the cutover the objects move over with what is in them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageState {
    pub seven_hours: Counter,
    pub week: Counter,
    pub month: Counter,
    /// This month, by the model that answered ([`ModelUse`]), in the order
    /// they were first used.
    pub models: Map<String, Value>,
}

impl UsageState {
    fn get(&self, w: Window) -> Counter {
        match w {
            Window::SevenHours => self.seven_hours,
            Window::Week => self.week,
            Window::Month => self.month,
        }
    }
}

fn model_use(v: Option<&Value>) -> ModelUse {
    v.and_then(|v| ModelUse::deserialize(v).ok())
        .unwrap_or_default()
}

/// The first day of the month that day `d` (since 1970) falls in.
fn month_day(d: i64) -> i64 {
    d - i64::from(civil_from_days(d).2) + 1
}

/// The start of the calendar week (Monday) or month that `now` falls in,
/// Harare time. Seven hours have no calendar: they start when they are used.
pub fn window_start(w: Window, now: i64) -> i64 {
    let day = (now + CAT).div_euclid(DAY);
    match w {
        Window::SevenHours => now,
        // 1 January 1970 was a Thursday.
        Window::Week => (day - (day + 3).rem_euclid(7)) * DAY - CAT,
        Window::Month => month_day(day) * DAY - CAT,
    }
}

/// When a window that opened at `start` ends.
pub fn window_end(w: Window, start: i64) -> i64 {
    match w {
        Window::SevenHours => start + 7 * HOUR,
        Window::Week => start + 7 * DAY,
        Window::Month => {
            let first = month_day((start + CAT).div_euclid(DAY));
            // 31 days on is always the next month, whatever this one's length.
            month_day(first + 31) * DAY - CAT
        }
    }
}

/// The state as of `now`: any window that has ended is empty again.
pub fn current(state: Option<&UsageState>, now: i64) -> UsageState {
    let open = |w: Window| {
        state
            .map(|s| s.get(w))
            .filter(|c| (c.start..window_end(w, c.start)).contains(&now))
            .unwrap_or(Counter {
                start: window_start(w, now),
                tokens: 0,
            })
    };
    let month = open(Window::Month);
    UsageState {
        seven_hours: open(Window::SevenHours),
        week: open(Window::Week),
        month,
        models: state
            .filter(|s| s.month.start == month.start)
            .map(|s| s.models.clone())
            .unwrap_or_default(),
    }
}

pub fn add(state: Option<&UsageState>, now: i64, model: &str, tokens: u64) -> UsageState {
    let mut s = current(state, now);
    for c in [&mut s.seven_hours, &mut s.week, &mut s.month] {
        c.tokens += tokens;
    }
    let m = model_use(s.models.get(model));
    s.models.insert(
        model.to_owned(),
        json!(ModelUse {
            answers: m.answers + 1,
            tokens: m.tokens + tokens,
        }),
    );
    s
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WindowReport {
    pub window: Window,
    pub used: u64,
    pub limit: u64,
    /// When the window ends; null for seven hours that nothing has opened yet.
    pub resets_at: Option<String>,
    #[serde(skip)]
    ends: i64,
}

pub fn report(state: &UsageState, plan: Plan) -> Vec<WindowReport> {
    WINDOWS
        .into_iter()
        .map(|window| {
            let c = state.get(window);
            let ends = window_end(window, c.start);
            let unopened = window == Window::SevenHours && c.tokens == 0;
            WindowReport {
                window,
                used: c.tokens,
                limit: limit(plan, window),
                resets_at: (!unopened).then(|| iso_timestamp(ends.max(0) as u64)),
                ends,
            }
        })
        .collect()
}

/// The used-up window that ends last: until then nothing more can be asked,
/// whatever the others say.
pub fn exceeded(windows: &[WindowReport]) -> Option<&WindowReport> {
    windows
        .iter()
        .filter(|w| w.used >= w.limit && w.resets_at.is_some())
        // The first of two that end together, as a stable sort would give.
        .rev()
        .max_by_key(|w| w.ends)
}

/// The windows that the last `tokens` took to their limit: each is named once,
/// by the answer that crossed it.
fn just_reached(windows: &[WindowReport], tokens: u64) -> impl Iterator<Item = Window> + '_ {
    windows
        .iter()
        .filter(move |w| w.used >= w.limit && w.used - tokens.min(w.used) < w.limit)
        .map(|w| w.window)
}

fn retry_after_s(ends: i64, now: i64) -> i64 {
    // Rounded up to a whole second.
    ((ends - now + 999) / 1000).clamp(1, RETRY_AFTER_MAX_S)
}

/// Tokens when the model did not say: a stopped stream, or a provider that
/// sends no usage block. About four characters to a token. An estimate, so
/// that such an answer is not free.
pub fn estimate_tokens(messages: &[Message], answer: &str) -> u64 {
    let chars: usize = messages.iter().map(|m| js::len(&m.content)).sum();
    (chars + js::len(answer)).div_ceil(4) as u64
}

/// What an answer takes from an allowance. Input the provider had just seen
/// costs about a fifth, and is counted so: a long chat sends itself again with
/// every question, and would use up a plan in a few of them otherwise.
pub fn counted_tokens(input: u64, output: u64, cached: u64) -> u64 {
    let seen = cached.min(input);
    // A fifth, rounded up with the rest.
    input - seen + output + seen.div_ceil(5)
}

/// Allowances are for signed-in people. An API key keeps its own monthly cap.
pub fn has_allowance(cfg: &Config, auth: &AuthContext) -> bool {
    auth.key_type == WORKOS_KEY_TYPE && cfg.person_usage_binding
}

/// Ask the person's counter: a read, or with `body` a count.
async fn counter<P: Platform>(
    p: &P,
    auth: &AuthContext,
    body: Option<Value>,
) -> Result<UsageState, String> {
    let req = HttpRequest {
        method: if body.is_some() { "POST" } else { "GET" }.into(),
        url: "https://person-usage/".into(),
        headers: vec![],
        body: body.map(|b| b.to_string()),
        timeout_ms: None,
    };
    let call = p.fetch_object(PERSON_USAGE_BINDING, &auth.owner_entity_id, req);
    let res = within(p, COUNTER_TIMEOUT_MS, "usage counter", call).await?;
    if !res.ok() {
        return Err(format!("usage counter answered {}", res.status));
    }
    serde_json::from_str(&res.body).map_err(|e| e.to_string())
}

/// `None` for the plan when it is not known: the amounts are then Free's,
/// which every plan has at least, and stop no one.
type Usage = (Option<Plan>, UsageState);

async fn read_usage<P: Platform>(
    p: &P,
    auth: &AuthContext,
    sign_in: Option<&str>,
    plan_age: Option<u64>,
) -> Result<Usage, String> {
    let (plan, state) =
        futures_util::future::join(plan_of(p, auth, sign_in, plan_age), counter(p, auth, None))
            .await;
    Ok((plan, state?))
}

/// The 429 for a signed-in person whose allowance is used up, or `None`. It
/// says which window and when it starts again, so the app can tell the person
/// and not only refuse them. Fails open: a counter that cannot be read must
/// not stop anyone.
pub async fn over_allowance<P: Platform>(p: &P, req: &Req, auth: &AuthContext) -> Option<Resp> {
    let sign_in = person_session_token(req, auth);
    let mut age = None;
    loop {
        let (plan, state) = match read_usage(p, auth, sign_in.as_deref(), age).await {
            Ok(u) => u,
            Err(e) => {
                console::warn(&format!("usage counter failed, limits not enforced {e}"));
                return None;
            }
        };
        // Not known is not Free: a paying member must not be stopped at the
        // Free amounts.
        let plan = plan?;
        let windows = report(&state, plan);
        let over = exceeded(&windows)?;
        if age.is_none() {
            // They may have just moved to a bigger plan: read it again before
            // saying no.
            age = Some(RECHECK_MS);
            continue;
        }
        let mut res = Resp::json(
            &json!({
                "error": "quota_exceeded",
                "tier": auth.tier,
                "plan": plan,
                "window": over.window,
                "resets_at": over.resets_at,
            }),
            429,
        );
        let wait = retry_after_s(over.ends, p.now_ms() as i64);
        res.set_header("retry-after", &wait.to_string());
        return Some(res);
    }
}

/// `GET /v1/usage`: what a signed-in person has used and what is left. Reading
/// it costs them nothing.
pub async fn handle_usage<P: Platform>(p: &P, cfg: &Config, req: &Req, auth: &AuthContext) -> Resp {
    if !has_allowance(cfg, auth) {
        return Resp::json(&json!({ "error": "usage_not_available" }), 404);
    }
    let sign_in = person_session_token(req, auth);
    match read_usage(p, auth, sign_in.as_deref(), Some(RECHECK_MS)).await {
        Ok((plan, state)) => {
            let mut models: Vec<(&String, ModelUse)> = state
                .models
                .iter()
                .map(|(k, v)| (k, model_use(Some(v))))
                .collect();
            models.sort_by_key(|(_, m)| std::cmp::Reverse(m.tokens));
            let models: Vec<Value> = models
                .into_iter()
                .map(|(k, m)| json!({ "model": k, "answers": m.answers, "tokens": m.tokens }))
                .collect();
            let mut res = Resp::json(
                &json!({
                    "plan": plan,
                    "windows": report(&state, plan.unwrap_or(Plan::Free)),
                    "models": models,
                }),
                200,
            );
            res.set_header("cache-control", "private, no-store");
            res
        }
        Err(e) => {
            console::error(&format!("usage counter failed {e}"));
            let mut res = Resp::json(&json!({ "error": "usage_unavailable" }), 503);
            res.set_header("retry-after", "5");
            res
        }
    }
}

/// Take an answer from the person's allowance. `whole` is false for one that
/// stopped or broke off part way. Never fails: a count that is lost must not
/// lose the answer with it.
pub async fn count_answer<P: Platform>(
    p: &P,
    cfg: &Config,
    req: &Req,
    auth: &AuthContext,
    asked: &[Message],
    answer: &InferenceResult,
    whole: bool,
) {
    // A cached answer costs nothing, so it takes nothing.
    if answer.cache_hit || !has_allowance(cfg, auth) {
        return;
    }
    let said = counted_tokens(
        answer.input_tokens,
        answer.output_tokens,
        answer.cached_tokens,
    );
    let tokens = if whole && said > 0 {
        said
    } else {
        estimate_tokens(asked, &answer.text)
    };
    if tokens == 0 {
        return;
    }
    let sign_in = person_session_token(req, auth);
    let (plan, state) = futures_util::future::join(
        plan_of(p, auth, sign_in.as_deref(), None),
        counter(
            p,
            auth,
            Some(json!({ "model": answer.model, "tokens": tokens })),
        ),
    )
    .await;
    match state {
        Ok(state) => {
            for w in just_reached(&report(&state, plan.unwrap_or(Plan::Free)), tokens) {
                // How often each limit is reached, so that raising one rests on
                // real use. A plan and a window: never who.
                let plan = plan.map_or("unknown", Plan::as_str);
                p.write_point(
                    LIMITS_DATASET,
                    &json!({ "indexes": [w], "blobs": [plan, w], "doubles": [1] }),
                )
                .await;
            }
        }
        Err(e) => console::error(&format!("usage not counted {e}")),
    }
}

/// What a person's Durable Object keeps things in.
#[allow(async_fn_in_trait)]
pub trait UsageStorage {
    async fn get(&self) -> Result<Option<UsageState>, String>;
    async fn put(&self, state: &UsageState) -> Result<(), String>;
    /// Wake up at `at` (milliseconds since the epoch), instead of any earlier
    /// time that was set.
    async fn set_alarm(&self, at: i64) -> Result<(), String>;
}

/// The `fetch` of a person's Durable Object: `body` is `None` for a read, and
/// `{ model, tokens }` for an answer to count. The read and the write cannot
/// interleave with another request's: the runtime holds other events back
/// while storage is being read.
pub async fn count_or_read<S: UsageStorage>(
    storage: &S,
    now: i64,
    body: Option<&str>,
) -> Result<HttpResponse, String> {
    let answer = |status, body: String| {
        Ok(HttpResponse {
            status,
            headers: vec![],
            body,
        })
    };
    let stored = storage.get().await?;
    let Some(body) = body else {
        return answer(200, json!(current(stored.as_ref(), now)).to_string());
    };
    let input: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let count = (
        input.get("model").and_then(Value::as_str),
        input
            .get("tokens")
            .and_then(Value::as_u64)
            .filter(|t| (1..1 << 53).contains(t)),
    );
    let (Some(model), Some(tokens)) = count else {
        return answer(400, "bad request".into());
    };
    let next = add(
        stored.as_ref(),
        now,
        &js::slice(model, MODEL_NAME_MAX),
        tokens,
    );
    storage.put(&next).await?;
    // Once a month, and moved on by any use in a later one: when it fires, the
    // person has not been back.
    if stored.is_none_or(|s| s.month.start != next.month.start) {
        let at = window_end(Window::Month, next.month.start) + KEEP_AFTER_MONTH_MS;
        storage.set_alarm(at).await?;
    }
    answer(200, json!(next).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{block_on, PersonStore};
    use crate::types::Role;

    /// `YYYY-MM-DDTHH:MM` in UTC, in milliseconds since the epoch.
    fn at(iso: &str) -> i64 {
        let n = |r: std::ops::Range<usize>| iso[r].parse::<i64>().unwrap();
        let (y, m, d) = (n(0..4), n(5..7), n(8..10));
        let day = (y - 1970) * 365..(y - 1970) * 366 + 366;
        let day = day
            .into_iter()
            .find(|z| {
                let (a, b, c) = civil_from_days(*z);
                (a, i64::from(b), i64::from(c)) == (y, m, d)
            })
            .unwrap();
        day * DAY + n(11..13) * HOUR + n(14..16) * 60_000
    }

    fn iso(ms: i64) -> String {
        iso_timestamp(ms as u64)
    }

    #[test]
    fn windows_turn_over_at_midnight_in_harare_weeks_on_monday_months_on_the_1st() {
        // Thursday 31 December 2026, 23:30 in Harare.
        let nye = at("2026-12-31T21:30");
        assert_eq!(
            iso(window_start(Window::Week, nye)),
            "2026-12-27T22:00:00.000Z"
        );
        let month = window_start(Window::Month, nye);
        assert_eq!(iso(month), "2026-11-30T22:00:00.000Z");
        assert_eq!(
            iso(window_end(Window::Month, month)),
            "2026-12-31T22:00:00.000Z"
        );
        // Half an hour later it is January, and still the same week.
        let jan = at("2026-12-31T22:00");
        assert_eq!(window_start(Window::Month, jan), jan);
        assert_eq!(
            window_start(Window::Week, jan),
            window_start(Window::Week, nye)
        );
        // A Sunday is in the week that began the Monday before.
        assert_eq!(
            iso(window_start(Window::Week, at("2027-01-03T12:00"))),
            "2026-12-27T22:00:00.000Z"
        );
        // A short month, and a leap one.
        for (day, end) in [
            ("2027-02-10T00:00", "2027-02-28T22:00:00.000Z"),
            ("2028-02-10T00:00", "2028-02-29T22:00:00.000Z"),
        ] {
            let start = window_start(Window::Month, at(day));
            assert_eq!(iso(window_end(Window::Month, start)), end);
        }
    }

    #[test]
    fn the_seven_hours_open_at_the_first_use_not_at_each_one() {
        let t0 = at("2026-12-28T08:00");
        let one = add(None, t0, "m", 100);
        let two = add(Some(&one), t0 + 6 * HOUR, "m", 50);
        assert_eq!(
            two.seven_hours,
            Counter {
                start: t0,
                tokens: 150
            }
        );
        let after = add(Some(&two), t0 + 7 * HOUR, "m", 5);
        assert_eq!(
            after.seven_hours,
            Counter {
                start: t0 + 7 * HOUR,
                tokens: 5
            }
        );
        assert_eq!(after.week.tokens, 155);
        assert_eq!(
            after.models["m"],
            json!({ "answers": 3, "tokens": 155 }),
            "answers are counted by model"
        );
    }

    #[test]
    fn the_month_and_its_models_are_empty_again_when_the_month_ends() {
        let s = add(None, at("2026-12-31T21:00"), "m", 100);
        let next = current(Some(&s), at("2026-12-31T22:30"));
        assert_eq!(next.month.tokens, 0);
        assert!(next.models.is_empty());
        assert_eq!(next.week.tokens, 100);
    }

    #[test]
    fn limits_grow_with_the_plan_and_with_the_window() {
        let plans = [Plan::Free, Plan::Plus, Plan::Pro];
        for p in plans {
            let of = WINDOWS.map(|w| limit(p, w));
            assert!(of[0] < of[1] && of[1] < of[2], "{of:?}");
        }
        for w in WINDOWS {
            let of = plans.map(|p| limit(p, w));
            assert!(of[0] < of[1] && of[1] < of[2], "{of:?}");
        }
        assert_eq!(LIMITS["plans"].as_object().unwrap().len(), plans.len());
    }

    #[test]
    fn the_window_that_ends_last_is_named_when_more_than_one_is_used_up() {
        let now = at("2026-12-28T08:00");
        let over = |tokens| {
            let r = report(&add(None, now, "m", tokens), Plan::Free);
            exceeded(&r).map(|w| w.window)
        };
        let hours = limit(Plan::Free, Window::SevenHours);
        assert_eq!(over(hours - 1), None);
        assert_eq!(over(hours), Some(Window::SevenHours));
        // The month ends (31 December) before the week does (3 January).
        assert_eq!(over(limit(Plan::Free, Window::Month)), Some(Window::Week));
    }

    #[test]
    fn retry_after_never_overflows_a_client_timer() {
        let now = at("2026-12-01T00:00");
        assert_eq!(retry_after_s(at("2026-12-31T00:00"), now), 86_400);
        assert_eq!(retry_after_s(now + 9_001, now), 10);
        assert_eq!(retry_after_s(now - DAY, now), 1);
    }

    #[test]
    fn an_answer_the_model_gave_no_count_for_is_estimated_and_seen_input_is_a_fifth() {
        let asked = [Message::new(Role::User, "x".repeat(40))];
        assert_eq!(estimate_tokens(&asked, &"y".repeat(8)), 12);
        assert_eq!(counted_tokens(10_000, 500, 9_000), 1_000 + 1_800 + 500);
        assert_eq!(counted_tokens(100, 1, 400), 21);
    }

    #[test]
    fn an_object_refuses_a_count_that_is_not_a_positive_whole_number() {
        let s = PersonStore::default();
        for bad in [
            "",
            "null",
            "{}",
            r#"{"model":"m","tokens":-5}"#,
            r#"{"model":"m","tokens":0}"#,
            r#"{"model":"m","tokens":1.5}"#,
            r#"{"model":"m","tokens":"9"}"#,
            r#"{"tokens":5}"#,
        ] {
            let r = block_on(count_or_read(&s, 0, Some(bad))).unwrap();
            assert_eq!(r.status, 400, "{bad}");
        }
        assert_eq!(block_on(count_or_read(&s, 0, None)).unwrap().status, 200);
        assert!(s.state.borrow().is_none(), "reading writes nothing");
    }

    #[test]
    fn an_object_wakes_a_week_after_the_month_and_is_told_so_once_a_month() {
        let s = PersonStore::default();
        let body = r#"{"model":"m","tokens":5}"#;
        let now = at("2026-12-28T08:00");
        block_on(count_or_read(&s, now, Some(body))).unwrap();
        assert_eq!(s.alarm.take(), Some(at("2027-01-07T22:00")));
        block_on(count_or_read(&s, now + DAY, Some(body))).unwrap();
        assert_eq!(s.alarm.take(), None);
        block_on(count_or_read(&s, now + 7 * DAY, Some(body))).unwrap();
        assert_eq!(s.alarm.take(), Some(at("2027-02-07T22:00")));
    }

    #[test]
    fn reads_and_writes_the_shape_the_typescript_object_stores() {
        let stored = r#"{"seven_hours":{"start":1798444800000,"tokens":4000},"week":{"start":1798408800000,"tokens":4000},"month":{"start":1796076000000,"tokens":4000},"models":{"@cf/zai-org/glm-5.3":{"answers":1,"tokens":4000}}}"#;
        let state: UsageState = serde_json::from_str(stored).unwrap();
        assert_eq!(serde_json::to_string(&state).unwrap(), stored);
        assert_eq!(
            window_start(Window::Month, at("2026-12-28T08:00")),
            state.month.start
        );
        assert_eq!(
            window_start(Window::Week, at("2026-12-28T08:00")),
            state.week.start
        );
    }
}
