//! A scripted [`Platform`] for tests: every port's tests use this one, so the
//! runtime is faked the same way everywhere.

use crate::allowance::{count_or_read, UsageState, UsageStorage};
use crate::platform::{AiOutput, HttpRequest, HttpResponse, Platform, StreamedResponse};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

type Responder = Box<dyn Fn(&HttpRequest) -> Option<Result<HttpResponse, String>>>;
type CallResponder = Box<dyn Fn(&str, &[Value]) -> Option<Result<Value, String>>>;
type StreamResponder = Box<dyn Fn(&HttpRequest) -> Option<Result<StreamedResponse, String>>>;
type AiStreamResponder = Box<dyn Fn(&str, &Value) -> Option<Result<AiOutput, String>>>;
type AiResponder = Box<dyn Fn(&str, &Value) -> Option<Result<Value, String>>>;

#[derive(Default)]
pub struct FakePlatform {
    /// Tried in order; the first that answers wins. No answer is a network error.
    pub responders: RefCell<Vec<Responder>>,
    pub ai: RefCell<Vec<AiResponder>>,
    /// Answers a request whose body is read as it arrives. No answer: one of
    /// `responders` answers it whole.
    pub streams: RefCell<Vec<StreamResponder>>,
    /// The same, for a model asked to stream.
    pub ai_streams: RefCell<Vec<AiStreamResponder>>,
    /// Every timer goes off at once. Off: none ever does.
    pub timers_fire: Cell<bool>,
    pub faults: RefCell<Vec<(&'static str, Fault)>>,
    /// Every outbound request, in order (over a service binding or not).
    pub requests: RefCell<Vec<HttpRequest>>,
    /// The binding each `fetch_service` call went over, in order.
    pub services: RefCell<Vec<String>>,
    /// Answers a typed call (`BINDING.method`). No answer is a missing binding.
    pub callees: RefCell<Vec<CallResponder>>,
    /// Every typed call, in order: (`BINDING.method`, arguments).
    pub calls: RefCell<Vec<(String, Vec<Value>)>>,
    /// Every `AI.run` call: (model, input, options).
    pub ai_calls: RefCell<Vec<(String, Value, Option<Value>)>>,
    pub kv: RefCell<HashMap<String, String>>,
    pub queue: RefCell<Vec<Value>>,
    pub secrets: RefCell<HashMap<String, String>>,
    pub now: RefCell<u64>,
    /// Each person's usage object, by the name it was asked for.
    pub people: RefCell<HashMap<String, PersonStore>>,
    /// The usage objects do not answer.
    pub people_down: Cell<bool>,
    /// Answers a Rate Limiting binding, asked (limiter, key). Unset: nobody may.
    pub limiter: RefCell<Option<Box<Limiter>>>,
    /// Every slot asked for: (limiter, key).
    pub slots: RefCell<Vec<(String, String)>>,
    /// Every Analytics Engine data point: (dataset, point).
    pub points: RefCell<Vec<(String, Value)>>,
}

type Limiter = dyn Fn(&str, &str) -> Result<bool, String>;

/// The storage of one person's usage object.
#[derive(Debug, Clone, Default)]
pub struct PersonStore {
    pub state: RefCell<Option<UsageState>>,
    pub alarm: Cell<Option<i64>>,
}

/// How a part of the platform is broken.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fault {
    Fails,
    /// It never answers. Set `timers_fire` as well.
    Hangs,
}

impl UsageStorage for PersonStore {
    async fn get(&self) -> Result<Option<UsageState>, String> {
        Ok(self.state.borrow().clone())
    }
    async fn put(&self, state: &UsageState) -> Result<(), String> {
        *self.state.borrow_mut() = Some(state.clone());
        Ok(())
    }
    async fn set_alarm(&self, at: i64) -> Result<(), String> {
        self.alarm.set(Some(at));
        Ok(())
    }
}

impl FakePlatform {
    pub fn new() -> Self {
        let p = Self::default();
        *p.now.borrow_mut() = 1_767_225_600_000; // 2026-01-01T00:00:00Z
        p
    }

    /// Answer requests whose URL starts with `prefix`.
    pub fn on(&self, prefix: &str, status: u16, body: &str) -> &Self {
        let (prefix, body) = (prefix.to_owned(), body.to_owned());
        self.responders.borrow_mut().push(Box::new(move |r| {
            r.url.starts_with(&prefix).then(|| {
                Ok(HttpResponse {
                    status,
                    headers: vec![],
                    body: body.clone(),
                })
            })
        }));
        self
    }

    pub fn on_fn(
        &self,
        f: impl Fn(&HttpRequest) -> Option<Result<HttpResponse, String>> + 'static,
    ) -> &Self {
        self.responders.borrow_mut().push(Box::new(f));
        self
    }

    pub fn on_call(
        &self,
        f: impl Fn(&str, &[Value]) -> Option<Result<Value, String>> + 'static,
    ) -> &Self {
        self.callees.borrow_mut().push(Box::new(f));
        self
    }

    pub fn on_ai(
        &self,
        f: impl Fn(&str, &Value) -> Option<Result<Value, String>> + 'static,
    ) -> &Self {
        self.ai.borrow_mut().push(Box::new(f));
        self
    }
}

impl FakePlatform {
    /// Break the call of this name.
    pub fn break_part(&self, part: &'static str, fault: Fault) {
        self.faults.borrow_mut().push((part, fault));
        if fault == Fault::Hangs {
            self.timers_fire.set(true);
        }
    }

    async fn fault(&self, part: &str) -> Result<(), String> {
        let faults = self.faults.borrow().clone();
        match faults.iter().find(|(p, _)| *p == part) {
            None => Ok(()),
            Some((_, Fault::Fails)) => Err("broken".into()),
            Some((_, Fault::Hangs)) => std::future::pending().await,
        }
    }
}

impl Platform for FakePlatform {
    async fn fetch(&self, req: HttpRequest) -> Result<HttpResponse, String> {
        self.requests.borrow_mut().push(req.clone());
        for r in self.responders.borrow().iter() {
            if let Some(out) = r(&req) {
                return out;
            }
        }
        Err(format!("no fake answer for {} {}", req.method, req.url))
    }

    async fn fetch_stream(&self, req: HttpRequest) -> Result<StreamedResponse, String> {
        for r in self.streams.borrow().iter() {
            if let Some(out) = r(&req) {
                self.requests.borrow_mut().push(req.clone());
                return out;
            }
        }
        let res = self.fetch(req).await?;
        Ok(StreamedResponse {
            status: res.status,
            headers: res.headers,
            body: Box::pin(futures_util::stream::iter([Ok(res.body.into_bytes())])),
        })
    }

    async fn sleep(&self, _ms: u32) {
        if !self.timers_fire.get() {
            std::future::pending().await
        }
    }

    async fn ai_run_stream(&self, model: &str, input: &Value) -> Result<AiOutput, String> {
        for r in self.ai_streams.borrow().iter() {
            if let Some(out) = r(model, input) {
                self.ai_calls
                    .borrow_mut()
                    .push((model.to_owned(), input.clone(), None));
                return out;
            }
        }
        self.ai_run(model, input, None).await.map(AiOutput::Json)
    }

    async fn fetch_service(&self, binding: &str, req: HttpRequest) -> Result<HttpResponse, String> {
        self.services.borrow_mut().push(binding.to_owned());
        self.fetch(req).await
    }

    async fn fetch_object(
        &self,
        _binding: &str,
        name: &str,
        req: HttpRequest,
    ) -> Result<HttpResponse, String> {
        if self.people_down.get() {
            return Err("down".into());
        }
        let store = self.people.borrow().get(name).cloned().unwrap_or_default();
        let now = self.now_ms() as i64;
        let out = count_or_read(&store, now, req.body.as_deref()).await;
        self.people.borrow_mut().insert(name.to_owned(), store);
        out
    }

    async fn take_slot(&self, limiter: &str, key: &str) -> Result<bool, String> {
        self.slots
            .borrow_mut()
            .push((limiter.to_owned(), key.to_owned()));
        match self.limiter.borrow().as_ref() {
            Some(l) => l(limiter, key),
            None => Ok(false),
        }
    }

    async fn write_point(&self, dataset: &str, point: &Value) {
        self.points
            .borrow_mut()
            .push((dataset.to_owned(), point.clone()));
    }

    async fn call_service(
        &self,
        binding: &str,
        method: &str,
        args: &[Value],
        _timeout_ms: u32,
    ) -> Result<Value, String> {
        let name = format!("{binding}.{method}");
        self.calls.borrow_mut().push((name.clone(), args.to_vec()));
        for c in self.callees.borrow().iter() {
            if let Some(out) = c(&name, args) {
                return out;
            }
        }
        Err(format!("no fake answer for {name}"))
    }

    async fn ai_run(
        &self,
        model: &str,
        input: &Value,
        options: Option<&Value>,
    ) -> Result<Value, String> {
        if model.contains("bge-m3") {
            self.fault("embedding").await?;
        }
        self.ai_calls
            .borrow_mut()
            .push((model.to_owned(), input.clone(), options.cloned()));
        for r in self.ai.borrow().iter() {
            if let Some(out) = r(model, input) {
                return out;
            }
        }
        Err(format!("no fake answer for AI model {model}"))
    }

    async fn kv_get(&self, key: &str) -> Result<Option<String>, String> {
        self.fault("kv_get").await?;
        Ok(self.kv.borrow().get(key).cloned())
    }

    async fn kv_put(&self, key: &str, value: &str, _ttl: Option<u64>) -> Result<(), String> {
        self.fault("kv_put").await?;
        self.kv
            .borrow_mut()
            .insert(key.to_owned(), value.to_owned());
        Ok(())
    }

    async fn kv_delete(&self, key: &str) -> Result<(), String> {
        self.fault("kv_delete").await?;
        self.kv.borrow_mut().remove(key);
        Ok(())
    }

    async fn queue_send(&self, message: &Value) -> Result<(), String> {
        self.fault("queue_send").await?;
        self.queue.borrow_mut().push(message.clone());
        Ok(())
    }

    async fn secret_store_get(&self, binding: &str) -> Result<Option<String>, String> {
        self.fault("secret_store_get").await?;
        Ok(self.secrets.borrow().get(binding).cloned())
    }

    fn now_ms(&self) -> u64 {
        *self.now.borrow()
    }

    fn random_bytes(&self, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
            .collect()
    }
}

/// Run a future to completion on the test thread.
pub fn block_on<F: std::future::Future>(f: F) -> F::Output {
    futures::executor::block_on(f)
}

/// The fields of a record that the live database would refuse it for: what its
/// own validators ask, copied on 2026-12-29 (`store-rules.ts`). A refused
/// record ends in the dead-letter queue.
pub fn refused_fields<'a>(collection: &str, doc: &serde_json::Map<String, Value>) -> Vec<&'a str> {
    let text = |k: &str| doc.get(k).is_some_and(Value::is_string);
    let int = |k: &str| doc.get(k).is_some_and(Value::is_u64);
    let of = |k: &str, allowed: &[&str]| {
        doc.get(k)
            .and_then(Value::as_str)
            .is_some_and(|v| allowed.contains(&v))
    };
    let rules: Vec<(&str, bool)> = match collection {
        "usageEvents" => vec![
            ("_schemaVersion", of("_schemaVersion", &["v3.1"])),
            ("apiKeyId", text("apiKeyId")),
            ("ownerEntityId", text("ownerEntityId")),
            ("endpoint", text("endpoint")),
            ("billingPeriod", text("billingPeriod")),
            ("requestCount", int("requestCount")),
            ("responseStatus", int("responseStatus")),
            ("createdAt", text("createdAt")),
        ],
        "serviceHealth" => vec![
            ("_schemaVersion", of("_schemaVersion", &["v3.1"])),
            ("serviceKey", text("serviceKey")),
            (
                "status",
                of("status", &["healthy", "degraded", "outage", "unknown"]),
            ),
            ("lastCheckedAt", text("lastCheckedAt")),
            ("updatedAt", text("updatedAt")),
        ],
        other => panic!("no recorded rule for {other}"),
    };
    rules
        .into_iter()
        .filter(|(_, ok)| !ok)
        .map(|(k, _)| k)
        .collect()
}
