//! The Cloudflare Workers entry point: the only module that touches the
//! runtime. Everything it calls is plain Rust over [`Platform`].

use crate::allowance::{UsageState, UsageStorage};
use crate::config::Config;
use crate::failure::console;
use crate::http::{Req, Resp};
use crate::platform::{AiOutput, HttpRequest, HttpResponse, Platform, StreamedResponse};
use crate::router;
use crate::sse::Out;
use crate::types::SinkMessage;
use futures_channel::{mpsc, oneshot};
use futures_util::StreamExt;
use js_sys::{Function, Reflect, JSON};
use serde_json::Value;
use std::cell::RefCell;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use worker::{
    durable_object, event, AbortController, ByteStream, Context, DurableObject, Env, Fetch,
    Headers, MessageBatch, MessageExt, Method, RequestInit, Response, Result, ScheduleContext,
    ScheduledEvent, State,
};

/// The Workers runtime behind [`Platform`].
struct WorkerPlatform {
    env: Env,
}

fn js_err(e: JsValue) -> String {
    e.as_string()
        .or_else(|| {
            Reflect::get(&e, &JsValue::from_str("message"))
                .ok()
                .and_then(|m| m.as_string())
        })
        .unwrap_or_else(|| "javascript exception".to_owned())
}

impl WorkerPlatform {
    fn binding(&self, name: &str) -> Option<JsValue> {
        Reflect::get(&self.env, &JsValue::from_str(name))
            .ok()
            .filter(|v| !v.is_undefined() && !v.is_null())
    }

    /// Call `binding.method(...args)` and await the promise it returns.
    async fn call(
        &self,
        binding: &str,
        method: &str,
        args: &[JsValue],
    ) -> std::result::Result<JsValue, String> {
        let target = self
            .binding(binding)
            .ok_or_else(|| format!("no {binding} binding"))?;
        let f: Function = Reflect::get(&target, &JsValue::from_str(method))
            .map_err(js_err)?
            .dyn_into()
            .map_err(|_| format!("{binding}.{method} is not a function"))?;
        let arr = js_sys::Array::new();
        for a in args {
            arr.push(a);
        }
        // Not `f.apply(...)`: on a service binding every property is a remote
        // one, so that would ask the other Worker for a method named `apply`.
        let out = Reflect::apply(&f, &target, &arr).map_err(js_err)?;
        JsFuture::from(js_sys::Promise::resolve(&out))
            .await
            .map_err(js_err)
    }
}

fn to_js(v: &Value) -> std::result::Result<JsValue, String> {
    JSON::parse(&v.to_string()).map_err(js_err)
}

fn from_js(v: &JsValue) -> std::result::Result<Value, String> {
    let json = JSON::stringify(v)
        .map_err(js_err)?
        .as_string()
        .ok_or("a binding returned a non-serialisable value")?;
    serde_json::from_str(&json).map_err(|e| e.to_string())
}

impl Platform for WorkerPlatform {
    async fn fetch(&self, req: HttpRequest) -> std::result::Result<HttpResponse, String> {
        let request = worker_request(&req)?;
        let response = match req.timeout_ms {
            Some(ms) => {
                let controller = AbortController::default();
                let signal = controller.signal();
                let timer = worker::Delay::from(std::time::Duration::from_millis(ms as u64));
                let fetcher = Fetch::Request(request);
                let fetch = fetcher.send_with_signal(&signal);
                futures_util_select(fetch, timer, controller).await?
            }
            None => Fetch::Request(request)
                .send()
                .await
                .map_err(|e| e.to_string())?,
        };
        http_response(response).await
    }

    async fn fetch_stream(
        &self,
        req: HttpRequest,
    ) -> std::result::Result<StreamedResponse, String> {
        let request = worker_request(&req)?;
        // Held for as long as the response is: dropping either stops the other end.
        let abort = AbortOnDrop(AbortController::default());
        let signal = abort.0.signal();
        let fetcher = Fetch::Request(request);
        let fetch = async {
            fetcher
                .send_with_signal(&signal)
                .await
                .map_err(|e| e.to_string())
        };
        let mut response = match req.timeout_ms {
            Some(ms) => crate::platform::within(self, ms, "request", fetch).await?,
            None => fetch.await?,
        };
        let status = response.status_code();
        let headers = response.headers().entries().collect();
        let body = match response.stream() {
            Ok(stream) => byte_stream(stream, Some(abort)),
            // No body at all.
            Err(_) => Box::pin(futures_util::stream::empty()),
        };
        Ok(StreamedResponse {
            status,
            headers,
            body,
        })
    }

    async fn sleep(&self, ms: u32) {
        worker::Delay::from(std::time::Duration::from_millis(ms.into())).await
    }

    async fn ai_run_stream(
        &self,
        model: &str,
        input: &Value,
    ) -> std::result::Result<AiOutput, String> {
        let args = [JsValue::from_str(model), to_js(input)?];
        let out = self.call("AI", "run", &args).await?;
        Ok(match out.dyn_into::<worker::web_sys::ReadableStream>() {
            Ok(stream) => AiOutput::Stream(byte_stream(stream.into(), None)),
            Err(whole) => AiOutput::Json(from_js(&whole)?),
        })
    }

    async fn fetch_service(
        &self,
        binding: &str,
        req: HttpRequest,
    ) -> std::result::Result<HttpResponse, String> {
        let service = self.env.service(binding).map_err(|e| e.to_string())?;
        let request = worker_request(&req)?;
        let call = service.fetch_request(request);
        let response = match req.timeout_ms {
            Some(ms) => {
                let timer = worker::Delay::from(std::time::Duration::from_millis(ms as u64));
                futures_util_select(call, timer, AbortController::default()).await?
            }
            None => call.await.map_err(|e| e.to_string())?,
        };
        http_response(response).await
    }

    async fn fetch_object(
        &self,
        binding: &str,
        name: &str,
        req: HttpRequest,
    ) -> std::result::Result<HttpResponse, String> {
        let request = worker_request(&req)?;
        let answer = async {
            let objects = self.env.durable_object(binding)?;
            objects
                .id_from_name(name)?
                .get_stub()?
                .fetch_with_request(request)
                .await
        };
        http_response(answer.await.map_err(|e| e.to_string())?).await
    }

    async fn take_slot(&self, limiter: &str, key: &str) -> std::result::Result<bool, String> {
        if self.binding(limiter).is_none() {
            return Ok(false);
        }
        let asked = to_js(&serde_json::json!({ "key": key }))?;
        let got = from_js(&self.call(limiter, "limit", &[asked]).await?)?;
        Ok(got.get("success") == Some(&Value::Bool(true)))
    }

    async fn write_point(&self, dataset: &str, point: &Value) {
        if self.binding(dataset).is_none() {
            return;
        }
        let written = match to_js(point) {
            Ok(point) => self.call(dataset, "writeDataPoint", &[point]).await,
            Err(e) => Err(e),
        };
        if let Err(e) = written {
            console::warn(&format!("data point not written {dataset} {e}"));
        }
    }

    async fn call_service(
        &self,
        binding: &str,
        method: &str,
        args: &[Value],
        timeout_ms: u32,
    ) -> std::result::Result<Value, String> {
        use futures_util::future::{select, Either};
        let args = args
            .iter()
            .map(to_js)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let timer = worker::Delay::from(std::time::Duration::from_millis(timeout_ms as u64));
        let call = self.call(binding, method, &args);
        futures_util::pin_mut!(call);
        let out = match select(call, timer).await {
            Either::Left((r, _)) => r?,
            // The call itself is not cancelled; the gateway stops waiting.
            Either::Right(_) => return Err("timeout".to_owned()),
        };
        from_js(&out)
    }

    async fn ai_run(
        &self,
        model: &str,
        input: &Value,
        options: Option<&Value>,
    ) -> std::result::Result<Value, String> {
        let mut args = vec![JsValue::from_str(model), to_js(input)?];
        if let Some(o) = options {
            args.push(to_js(o)?);
        }
        let out = self.call("AI", "run", &args).await?;
        from_js(&out)
    }

    async fn kv_get(&self, key: &str) -> std::result::Result<Option<String>, String> {
        let v = self
            .call("AUTH_CACHE", "get", &[JsValue::from_str(key)])
            .await?;
        Ok(v.as_string())
    }

    async fn kv_put(
        &self,
        key: &str,
        value: &str,
        ttl: Option<u64>,
    ) -> std::result::Result<(), String> {
        let mut args = vec![JsValue::from_str(key), JsValue::from_str(value)];
        if let Some(t) = ttl {
            args.push(to_js(&serde_json::json!({ "expirationTtl": t }))?);
        }
        self.call("AUTH_CACHE", "put", &args).await.map(|_| ())
    }

    async fn kv_delete(&self, key: &str) -> std::result::Result<(), String> {
        self.call("AUTH_CACHE", "delete", &[JsValue::from_str(key)])
            .await
            .map(|_| ())
    }

    async fn queue_send(&self, message: &Value) -> std::result::Result<(), String> {
        self.call("SINK", "send", &[to_js(message)?])
            .await
            .map(|_| ())
    }

    async fn secret_store_get(&self, binding: &str) -> std::result::Result<Option<String>, String> {
        let v = self.call(binding, "get", &[]).await?;
        Ok(v.as_string())
    }

    fn now_ms(&self) -> u64 {
        js_sys::Date::now() as u64
    }

    fn random_bytes(&self, n: usize) -> Vec<u8> {
        let mut buf = vec![0u8; n];
        getrandom::fill(&mut buf).expect("crypto.getRandomValues");
        buf
    }
}

/// Stops a request nobody waits for any more. Aborting one that has finished
/// does nothing.
struct AbortOnDrop(AbortController);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        std::mem::take(&mut self.0).abort();
    }
}

/// A body from the runtime. `abort` goes with it.
fn byte_stream(stream: ByteStream, abort: Option<AbortOnDrop>) -> crate::platform::ByteStream {
    Box::pin(stream.map(move |chunk| {
        let _with_the_body = &abort;
        chunk.map_err(|e| e.to_string())
    }))
}

/// The runtime request for an [`HttpRequest`].
fn worker_request(req: &HttpRequest) -> std::result::Result<worker::Request, String> {
    let headers = Headers::new();
    for (k, v) in &req.headers {
        headers.set(k, v).map_err(|e| e.to_string())?;
    }
    let mut init = RequestInit::new();
    init.with_method(Method::from(req.method.clone()))
        .with_headers(headers);
    if let Some(body) = &req.body {
        init.with_body(Some(JsValue::from_str(body)));
    }
    worker::Request::new_with_init(&req.url, &init).map_err(|e| e.to_string())
}

/// An [`HttpResponse`] from the runtime's response.
async fn http_response(
    mut response: worker::Response,
) -> std::result::Result<HttpResponse, String> {
    let status = response.status_code();
    let headers = response.headers().entries().collect();
    let body = response.text().await.map_err(|e| e.to_string())?;
    Ok(HttpResponse {
        status,
        headers,
        body,
    })
}

/// The fetch, or a timeout that aborts it, whichever finishes first.
async fn futures_util_select(
    fetch: impl std::future::Future<Output = worker::Result<worker::Response>>,
    timer: worker::Delay,
    controller: AbortController,
) -> std::result::Result<worker::Response, String> {
    use futures_util::future::{select, Either};
    futures_util::pin_mut!(fetch);
    match select(fetch, timer).await {
        Either::Left((r, _)) => r.map_err(|e| e.to_string()),
        Either::Right(_) => {
            controller.abort();
            Err("timeout".to_owned())
        }
    }
}

/// A binding as a string, whether it is a `[vars]` entry or a Worker secret.
fn binding(env: &Env, name: &str) -> Option<String> {
    env.var(name)
        .map(|v| v.to_string())
        .or_else(|_| env.secret(name).map(|s| s.to_string()))
        .ok()
}

fn config_from(env: &Env) -> Config {
    let b = |n: &str| binding(env, n);
    Config {
        cf_account_id: b("CF_ACCOUNT_ID"),
        cf_gateway_id: b("CF_GATEWAY_ID"),
        cf_route_name: b("CF_ROUTE_NAME"),
        core_url: b("CORE_URL"),
        shamwari_core_token: b("SHAMWARI_CORE_TOKEN"),
        own_sites: b("OWN_SITES"),
        nyuchi_api_url: b("NYUCHI_API_URL"),
        servers_api_enabled: b("SERVERS_API_ENABLED"),
        servers_api_url: b("SERVERS_API_URL"),
        servers_api_token: b("SERVERS_API_TOKEN"),
        servers_api_internal_key: b("SERVERS_API_INTERNAL_KEY"),
        servers_api_binding: env.service(crate::keys::SERVERS_API_BINDING).is_ok(),
        live_binding: env.service(crate::live::LIVE_BINDING).is_ok(),
        person_usage_binding: env
            .durable_object(crate::allowance::PERSON_USAGE_BINDING)
            .is_ok(),
        metrics_binding: WorkerPlatform { env: env.clone() }
            .binding(crate::metrics::METRICS_BINDING)
            .is_some(),
        commit: env
            .get_binding::<worker::WorkerVersionMetadata>("CF_VERSION_METADATA")
            .ok()
            .map(|v| v.tag()),
        workos_client_id: b("WORKOS_CLIENT_ID"),
        workos_issuer: b("WORKOS_ISSUER"),
        workos_audience: b("WORKOS_AUDIENCE"),
        workos_jwks_url: b("WORKOS_JWKS_URL"),
        workos_monthly_token_cap: b("WORKOS_MONTHLY_TOKEN_CAP"),
        workos_max_token_age_seconds: b("WORKOS_MAX_TOKEN_AGE_SECONDS"),
        saved_chats: b("SAVED_CHATS"),
        cors_origins: b("CORS_ORIGINS"),
        embedding_model: b("EMBEDDING_MODEL"),
        ground_top_k: b("GROUND_TOP_K"),
        auth_cache_ttl: b("AUTH_CACHE_TTL"),
        economy_model: b("ECONOMY_MODEL"),
        standard_model: b("STANDARD_MODEL"),
        direct_chat_models: b("DIRECT_CHAT_MODELS"),
        surface: b("SURFACE"),
        mind_available: b("MIND_AVAILABLE"),
        channel_webhook_secret: b("CHANNEL_WEBHOOK_SECRET"),
        channel_token: b("CHANNEL_API_KEY"),
        sink_enabled: b("SINK_ENABLED"),
    }
}

#[event(fetch)]
async fn fetch(mut request: worker::Request, env: Env, ctx: Context) -> Result<Response> {
    let method = request.method().to_string();
    let url = request.url()?.to_string();
    let headers: Vec<(String, String)> = request
        .headers()
        .entries()
        .map(|(k, v)| (k.to_ascii_lowercase(), v))
        .collect();
    let body = if matches!(method.as_str(), "GET" | "HEAD" | "OPTIONS") {
        String::new()
    } else {
        request.text().await.unwrap_or_default()
    };
    let req = Req {
        method,
        url,
        headers,
        body,
    };

    // The handler runs to its end whether or not the caller is still there: a
    // streamed answer is metered and kept after its last piece has gone out.
    // Until the first piece it can still answer with an ordinary response.
    let (answer, answered) = oneshot::channel();
    let (pieces, rest) = mpsc::unbounded();
    let out = Pipe {
        answer: RefCell::new(Some(answer)),
        pieces,
    };
    ctx.wait_until(async move {
        let platform = WorkerPlatform { env: env.clone() };
        let cfg = config_from(&env);
        router::serve(&platform, &cfg, req, &out, |res| out.answer(res, false)).await;
    });
    match answered.await {
        Ok((res, false)) => to_response(res),
        Ok((head, true)) => Response::builder()
            .with_status(head.status)
            .with_headers(worker_headers(&head)?)
            .from_stream(rest.map(Ok::<Vec<u8>, worker::Error>)),
        // Only when the handler itself was thrown away.
        Err(_) => to_response(router::internal_error("the handler ended early")),
    }
}

/// The caller's end of a streamed answer. The runtime drops the other side
/// when the caller goes away, and [`Out::send`] then says so.
struct Pipe {
    /// The response, and whether its body follows in pieces. Gone once sent.
    answer: RefCell<Option<oneshot::Sender<(Resp, bool)>>>,
    pieces: mpsc::UnboundedSender<Vec<u8>>,
}

impl Pipe {
    /// The first response wins: after a stream started, what the handler
    /// returns is not sent.
    fn answer(&self, res: Resp, streams: bool) {
        if let Some(answer) = self.answer.borrow_mut().take() {
            let _ = answer.send((res, streams));
        }
    }
}

impl Out for Pipe {
    fn start(&self, head: Resp) {
        self.answer(head, true);
    }
    fn send(&self, events: &str) -> bool {
        self.pieces
            .unbounded_send(events.as_bytes().to_vec())
            .is_ok()
    }
    fn end(&self) {
        self.pieces.close_channel();
    }
}

fn worker_headers(res: &Resp) -> Result<Headers> {
    let headers = Headers::new();
    for (k, v) in &res.headers {
        headers.append(k, v)?;
    }
    Ok(headers)
}

/// The runtime's `Response` for one of ours. A null-body status (204, 304,
/// ...) is built with no body at all, as `new Response(null, ...)`: the
/// runtime refuses one with a body, even an empty string. Headers are
/// appended, never set, so a header a route repeats stays repeated.
fn to_response(res: Resp) -> Result<Response> {
    let builder = Response::builder()
        .with_status(res.status)
        .with_headers(worker_headers(&res)?);
    Ok(if Resp::is_null_body_status(res.status) {
        builder.empty()
    } else {
        builder.fixed(res.body.into_bytes())
    })
}

/// The `shamwari-sink` consumer (TypeScript `queue`): drain the batch into
/// the Servers API, acknowledge what was stored, hand back what was refused,
/// and fail the batch on a transient error so the queue retries what is left
/// (five times, then the DLQ).
///
/// Not bound in wrangler.toml until the cutover: a queue has one consumer,
/// and until then it is the TypeScript Worker.
#[event(queue)]
async fn queue(batch: MessageBatch<SinkMessage>, env: Env, _ctx: Context) -> Result<()> {
    let platform = WorkerPlatform { env: env.clone() };
    let cfg = config_from(&env);
    let raw: Vec<_> = batch.raw_iter().collect();
    let mut docs = Vec::with_capacity(raw.len());
    let mut index = Vec::with_capacity(raw.len());
    for (i, m) in raw.iter().enumerate() {
        let parsed = JSON::stringify(&m.body())
            .ok()
            .and_then(|s| s.as_string())
            .and_then(|s| serde_json::from_str::<SinkMessage>(&s).ok());
        match parsed {
            Some(doc) => {
                docs.push(doc);
                index.push(i);
            }
            // Never dropped: after its retries it is in the DLQ, with the
            // other refused records.
            None => {
                console::error("sink parked a document: status=400 error=unreadable_message");
                m.retry();
            }
        }
    }
    let drained = crate::gateway::handle_queue(&platform, &cfg, &docs).await;
    for i in &drained.acked {
        if let Some(m) = index.get(*i).and_then(|j| raw.get(*j)) {
            m.ack();
        }
    }
    for i in &drained.retry {
        if let Some(m) = index.get(*i).and_then(|j| raw.get(*j)) {
            m.retry();
        }
    }
    match drained.error {
        Some(e) => Err(worker::Error::RustError(e)),
        None => Ok(()),
    }
}

/// The weekly degradation probe (TypeScript `scheduled`). No cron triggers it
/// until the cutover, so the probe never runs twice a week.
#[event(scheduled)]
async fn scheduled(_event: ScheduledEvent, env: Env, _ctx: ScheduleContext) {
    let platform = WorkerPlatform { env: env.clone() };
    let cfg = config_from(&env);
    crate::gateway::handle_scheduled(&platform, &cfg).await;
}

/// One per signed-in person: the single place their use is added up
/// (`allowance.rs`). It has the name and the stored shape of the TypeScript
/// class, so that at the cutover the objects can move over as they are.
#[durable_object(alarm)]
pub struct PersonUsage {
    state: State,
}

/// The one key the TypeScript class stores under.
const USAGE_KEY: &str = "usage";

impl DurableObject for PersonUsage {
    fn new(state: State, _env: Env) -> Self {
        PersonUsage { state }
    }

    async fn fetch(&self, mut req: worker::Request) -> Result<Response> {
        let body = match req.method() {
            Method::Post => Some(req.text().await.unwrap_or_default()),
            _ => None,
        };
        let now = js_sys::Date::now() as i64;
        let res = crate::allowance::count_or_read(self, now, body.as_deref())
            .await
            .map_err(worker::Error::RustError)?;
        Ok(Response::ok(res.body)?.with_status(res.status))
    }

    /// The month is over and the person has not been back.
    async fn alarm(&self) -> Result<Response> {
        self.state.storage().delete_all().await?;
        Response::empty()
    }
}

impl UsageStorage for PersonUsage {
    async fn get(&self) -> std::result::Result<Option<UsageState>, String> {
        let stored = self.state.storage().get(USAGE_KEY).await;
        stored.map_err(|e| e.to_string())
    }
    async fn put(&self, state: &UsageState) -> std::result::Result<(), String> {
        // Through JSON, so that what is stored is a plain object, as
        // TypeScript writes it, and never a JavaScript `Map`.
        let value = serde_json::to_value(state).map_err(|e| e.to_string())?;
        self.state
            .storage()
            .put_raw(USAGE_KEY, to_js(&value)?)
            .await
            .map_err(|e| e.to_string())
    }
    async fn set_alarm(&self, at: i64) -> std::result::Result<(), String> {
        let from_now = at - js_sys::Date::now() as i64;
        self.state
            .storage()
            .set_alarm(from_now)
            .await
            .map_err(|e| e.to_string())
    }
}
