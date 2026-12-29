//! What the gateway needs from its runtime, as one trait.
//!
//! Production implements it with the Workers `fetch`, the `AI` binding, the
//! `AUTH_CACHE` KV namespace, the `SINK` queue, the Secrets Store and
//! `Date.now()` (see `worker_entry`). Tests implement it with scripted
//! answers. Nothing outside `worker_entry` touches the runtime, so every rule
//! the gateway enforces runs under `cargo test` on the host.

use futures_util::stream::{self, Stream};
use serde_json::Value;
use std::pin::Pin;

/// A body that is read as it arrives. Dropping it stops the sender.
pub type ByteStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, String>>>>;

/// A response whose body is still arriving.
pub struct StreamedResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: ByteStream,
}

impl StreamedResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// The rest of the body, as text.
    pub async fn text(mut self) -> Result<String, String> {
        use futures_util::StreamExt;
        let mut out = Vec::new();
        while let Some(chunk) = self.body.next().await {
            out.extend(chunk?);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}

/// What a model asked to stream answers with: some ignore it and answer whole.
pub enum AiOutput {
    Json(Value),
    Stream(ByteStream),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HttpRequest {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<String>,
    /// Abort the request after this many milliseconds (the TypeScript
    /// gateway's `AbortSignal.timeout`). `None` means the runtime's own limit.
    pub timeout_ms: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl HttpResponse {
    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[allow(async_fn_in_trait)]
pub trait Platform {
    /// An outbound HTTPS request. `Err` is a network-level failure or a timeout.
    async fn fetch(&self, req: HttpRequest) -> Result<HttpResponse, String>;

    /// The same request, with the body read as it arrives. `timeout_ms` bounds
    /// the wait for the headers, not the body.
    async fn fetch_stream(&self, req: HttpRequest) -> Result<StreamedResponse, String> {
        let res = self.fetch(req).await?;
        Ok(StreamedResponse {
            status: res.status,
            headers: res.headers,
            body: Box::pin(stream::iter([Ok(res.body.into_bytes())])),
        })
    }

    /// Resolves after `ms` milliseconds. A runtime without a timer never does.
    async fn sleep(&self, ms: u32) {
        let _ = ms;
        std::future::pending().await
    }

    /// The same request over a service binding (`[[services]]` in
    /// `wrangler.toml`) to another Worker on the account: it never leaves
    /// Cloudflare and needs no public hostname. `binding` names the binding;
    /// the URL's host is ignored by the binding, its path and query are kept.
    async fn fetch_service(&self, binding: &str, req: HttpRequest) -> Result<HttpResponse, String> {
        // No binding unless the runtime provides one: fail closed, never
        // fall back to the public internet.
        let _ = req;
        Err(format!("no service binding {binding}"))
    }

    /// A request to the Durable Object of `binding` that is named `name`.
    async fn fetch_object(
        &self,
        binding: &str,
        name: &str,
        req: HttpRequest,
    ) -> Result<HttpResponse, String> {
        let _ = (name, req);
        Err(format!("no durable object binding {binding}"))
    }

    /// Whether `key` may go on, by a Rate Limiting binding (`limit({ key })`).
    /// With no such binding nobody may.
    async fn take_slot(&self, limiter: &str, key: &str) -> Result<bool, String> {
        let _ = (limiter, key);
        Ok(false)
    }

    /// One data point for an Analytics Engine dataset (`writeDataPoint`).
    /// Nothing waits for it, and a missing binding is no error.
    async fn write_point(&self, dataset: &str, point: &Value) {
        let _ = (dataset, point);
    }

    /// A typed call (Workers RPC) of a module over its service binding:
    /// `env.BINDING.method(...args)`. `Err` is a missing binding, a throw, or
    /// `"timeout"` when nothing came back in `timeout_ms`.
    async fn call_service(
        &self,
        binding: &str,
        method: &str,
        args: &[Value],
        timeout_ms: u32,
    ) -> Result<Value, String> {
        let _ = (args, timeout_ms);
        Err(format!("no service binding {binding}.{method}"))
    }

    /// Run a Workers AI model. `options` is the third argument of `AI.run`
    /// (the AI Gateway options object), never part of the input.
    async fn ai_run(
        &self,
        model: &str,
        input: &Value,
        options: Option<&Value>,
    ) -> Result<Value, String>;

    /// The same, asked to stream (`stream: true` is in `input`).
    async fn ai_run_stream(&self, model: &str, input: &Value) -> Result<AiOutput, String> {
        self.ai_run(model, input, None).await.map(AiOutput::Json)
    }

    /// `AUTH_CACHE.get(key)`.
    async fn kv_get(&self, key: &str) -> Result<Option<String>, String>;

    /// `AUTH_CACHE.put(key, value, { expirationTtl })`.
    async fn kv_put(&self, key: &str, value: &str, ttl_seconds: Option<u64>) -> Result<(), String>;

    /// `AUTH_CACHE.delete(key)`.
    async fn kv_delete(&self, key: &str) -> Result<(), String>;

    /// `SINK.send(message)`: the queue that drains into Core.
    async fn queue_send(&self, message: &Value) -> Result<(), String>;

    /// A Secrets Store binding's value (`CF_AIG_TOKEN.get()`).
    async fn secret_store_get(&self, binding: &str) -> Result<Option<String>, String>;

    /// Milliseconds since the Unix epoch.
    fn now_ms(&self) -> u64;

    /// `n` cryptographically random bytes.
    fn random_bytes(&self, n: usize) -> Vec<u8>;
}

/// How long keeping a record may take. A whole answer goes out once its record
/// is kept, so a queue or a store that hangs must not hold it.
pub const KEEP_TIMEOUT_MS: u32 = 2_000;

/// `withTimeout` in `timeout.ts`: bound work that has no abort signal of its
/// own. The work itself is dropped; the caller stops waiting and degrades.
pub async fn within<P: Platform, T>(
    p: &P,
    ms: u32,
    label: &str,
    work: impl std::future::Future<Output = Result<T, String>>,
) -> Result<T, String> {
    use futures_util::future::{select, Either};
    let timer = p.sleep(ms);
    futures_util::pin_mut!(work);
    futures_util::pin_mut!(timer);
    match select(work, timer).await {
        Either::Left((out, _)) => out,
        Either::Right(_) => Err(format!("{label} timed out")),
    }
}
