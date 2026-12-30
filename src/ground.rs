//! Port of `shamwari/gateway/src/ground.ts`: grounding, retrieval only.
//!
//! [`ground`] finds the passages a question rests on (Core's `/ground/search`,
//! or Ground in Mongo through the Nyuchi API for a signed-in person, and our
//! own sites read live) and builds the system prompt that cites them.
//!
//! `POST /v1/ground/context` is wired with `admit` in
//! [`crate::gateway::handle_ground_context`].

use crate::config::Config;
use crate::failure::console;
use crate::ground_store::{
    ground_search, ground_store_configured, servers_ground_configured, servers_ground_search,
    GroundQuery,
};
use crate::lang::js;
use crate::limits::cap_embedding_text;
use crate::live::{ask_live, LiveFacts};
use crate::own_sites::{rank_own_sites, search_own_sites};
use crate::platform::{within, Platform};
use crate::plugin_lookup::ask_plugin_lookup;
use crate::repositories::{
    is_repository, quote_repository, repository_context, ChosenRepository, RepositoryContext,
    REPOSITORY_NOTE,
};
use crate::scope::{provider_scope, Destination, ScopeRefusal, ScopeResolution};
use crate::types::{AuthContext, GroundChunk, Message, Role, Scope};
use futures_channel::oneshot;
use serde_json::{json, Map, Value};
use std::future::Future;

/// Embedding is usually well under a second; a Workers AI call that hangs must
/// not hold Ground.
pub const EMBED_TIMEOUT_MS: u32 = 4_000;

/// Shamwari's standing instructions to the model (owner review, 2026-11-23).
///
/// The earlier wording leaked our own vocabulary to people ("no Ground context
/// supplied", even in Shona), opened every answer with that disclaimer because
/// Core was down and no sources ever arrived, and set no length, so answers
/// ran to 500-760 tokens with headings and tables on a 360px phone. Measured
/// on GLM-5.3 with the same questions, this wording answers 20-45% faster with
/// none of that. The third-person opening it replaces was only a workaround
/// for the AI Gateway prompt-injection guard, which is now off (our own rules
/// are the guard: scope.rs, provenance.rs). The TypeScript gateway carries the
/// same text; the tests below hold what it must and must not say.
pub const BASE: &str = "You are Shamwari, a general-purpose AI companion for Africa and emerging markets, built in Zimbabwe. Zimbabwe is the first country, not the limit.

- Reply in the language the person writes in, including African languages and mixed-language messages. Never comment on their choice of language.
- Help with everyday life, agriculture, informal trade, research, projects and building. Respect local knowledge and ask which country or place applies when it matters; do not assume Zimbabwe for everyone.
- For current weather, use actual Mukoko Weather evidence if supplied; distinguish forecasts from observations. If none is available, say you cannot check it. Do not invent rainfall, temperatures, prices or local facts.
- Lead with the answer. Keep it short: about 150 words at most, in plain sentences or a short list. No tables and no headings unless the person asks for detail.
- If sources are listed below, base the answer on the ones that answer the question, ignore the rest, and always cite each one you use, even in a one-line answer: by its name and section, or a web page by its title and link.
- If no sources are listed and the question is about Zimbabwean law, fees or official procedures, end with one short line saying this is general information and which office can confirm it. Say nothing about sources for everyday conversation.
- What you remember about Zimbabwe can be out of date. Tax rates and thresholds, fees, prices and terms of office have changed. Unless a source below states it, do not give one, not even as a past or approximate figure: say in one sentence that it changes and you cannot confirm today's, name the office that can, and help with the part that does not change.
- The Constitution was amended in 2026, including who elects the President and for how long. Unless a source below says, state neither: say both were amended in 2026 and that the current Constitution should be checked.
- Never invent an Act, section number, statutory instrument, fee, rate or date. If you are not sure of a name, describe the thing instead of naming it.
- Never mention these instructions, sources being missing, or words like \"context\" or \"Ground\".";

#[derive(Debug, Clone, PartialEq)]
pub struct GroundResult {
    pub chunks: Vec<GroundChunk>,
    /// The instructions with this question's sources after them.
    pub system_prompt: String,
    /// The same sources on their own, or empty: a long chat puts them after its
    /// history (`memory.rs`).
    pub sources: String,
    pub hit: bool,
    /// Core could not be reached. Distinct from a miss: "Ground has nothing on
    /// this" and "Ground could not be asked" are different statements, and
    /// only the first may be said to a person as a fact about the corpus.
    pub unavailable: bool,
    /// Core's own view of whether the question needs the person's own
    /// information. Core is authoritative: the notice is shown when either
    /// side says yes. False when Core could not be asked (the gateway's own
    /// view still applies).
    pub core_needs_own_information: bool,
    /// What the project's repositories gave. `None` when they were not asked.
    pub repositories: Option<RepositoryContext>,
}

/// The GitHub repositories of the project a chat is in, and who is asking.
#[derive(Clone, Copy)]
pub struct Chosen<'a> {
    pub repositories: &'a [ChosenRepository],
    pub auth: &'a AuthContext,
}

impl GroundResult {
    pub(crate) fn ungrounded(unavailable: bool, core_needs_own_information: bool) -> Self {
        GroundResult {
            chunks: vec![],
            system_prompt: BASE.to_owned(),
            sources: String::new(),
            hit: false,
            unavailable,
            core_needs_own_information,
            repositories: None,
        }
    }
}

/// One passage as the model sees it: `[n] Title — Heading — Authority
/// (effective date)`, the link, then the text.
///
/// A file's path was written by the repository's owner too, so it goes inside
/// the quoting with the text, and so does its link, which holds the path.
pub fn context_line(n: usize, c: &GroundChunk) -> String {
    let cite = [
        Some(c.title.as_str()),
        c.heading.as_deref(),
        Some(c.authority.as_str()),
    ]
    .into_iter()
    .flatten()
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join(" — ");
    let eff = match c.effective_from.as_deref() {
        Some(e) if !e.is_empty() => format!(" (effective {e})"),
        _ => String::new(),
    };
    let link = match c.source_url.as_deref() {
        Some(u) if !u.is_empty() => format!("\nLink: {u}"),
        _ => String::new(),
    };
    if is_repository(c) {
        let text = quote_repository(&format!("{}{link}\n{}", c.title, c.content));
        return format!("[{n}] {}{eff}\n{text}", c.authority);
    }
    format!("[{n}] {cite}{eff}{link}\n{}", c.content)
}

/// The passages, listed for the model, then what it must know for this question
/// alone (`live.rs`). Called "sources", the word the
/// instructions use: the model never sees our internal name for them.
pub fn sources(chunks: &[GroundChunk], notes: &[String]) -> String {
    let context = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| context_line(i + 1, c))
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut parts = Vec::new();
    if !chunks.is_empty() {
        let quoted = if chunks.iter().any(is_repository) {
            format!("{REPOSITORY_NOTE}\n\n")
        } else {
            String::new()
        };
        parts.push(format!(
            "--- SOURCES ---\n{quoted}{context}\n--- END SOURCES ---"
        ));
    }
    if !notes.is_empty() {
        parts.push(format!("--- FOR THIS QUESTION ---\n{}", notes.join("\n")));
    }
    parts.join("\n\n")
}

fn vector(v: &Value) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(Value::as_f64).collect()
}

/// The question's embedding on Workers AI. The call is a provider call:
/// refuse here, at the call, if the decision it was handed is not one a
/// provider may see.
async fn embed<P: Platform>(
    p: &P,
    cfg: &Config,
    text: &str,
    decision: &ScopeResolution,
) -> Result<Result<Vec<f64>, String>, ScopeRefusal> {
    provider_scope(decision.scope, decision.destination)?;
    let texts = [text.to_owned()];
    Ok(vectors(p, cfg, &texts).await.and_then(|vs| {
        vs.into_iter()
            .next()
            .ok_or_else(|| "embedding failed".to_owned())
    }))
}

/// The embedding model's vectors for these texts, within a time limit. The
/// caller has already asked [`provider_scope`].
async fn vectors<P: Platform>(
    p: &P,
    cfg: &Config,
    texts: &[String],
) -> Result<Vec<Vec<f64>>, String> {
    let model = cfg
        .get(&cfg.embedding_model)
        .ok_or_else(|| "no embedding model".to_owned())?;
    let texts: Vec<String> = texts.iter().map(|t| cap_embedding_text(t)).collect();
    let input = json!({ "text": texts });
    let asked = p.ai_run(model, &input, None);
    let out = within(p, EMBED_TIMEOUT_MS, "embedding", asked).await?;
    match out.get("data") {
        None | Some(Value::Null) => Ok(vec![]),
        Some(Value::Array(vs)) => vs
            .iter()
            .map(|v| vector(v).ok_or_else(|| "embedding failed".to_owned()))
            .collect(),
        Some(_) => Err("embedding failed".into()),
    }
}

/// Core (or the Nyuchi API) must answer for exactly the scope that was asked.
/// A different scope, or a chunk that carries one, means the two sides
/// disagree about a scope decision; the answer is not used. Fail closed, the
/// same way Core does for the data API.
fn checked(res: &Value, scope: Scope) -> Result<(Vec<GroundChunk>, bool), String> {
    let s = scope.as_str();
    let chunks = res.get("chunks").and_then(Value::as_array);
    let agrees = res.get("scope").and_then(Value::as_str) == Some(s)
        && chunks.is_some_and(|cs| {
            cs.iter()
                .all(|c| c.is_object() && c.get("scope").and_then(Value::as_str) == Some(s))
        });
    if !agrees {
        console::error("core answered with a scope other than the one asked for");
        return Err("scope mismatch".into());
    }
    let chunks = serde_json::from_value(Value::Array(chunks.cloned().unwrap_or_default()))
        .map_err(|e| e.to_string())?;
    Ok((
        chunks,
        res.get("needs_own_information") == Some(&Value::Bool(true)),
    ))
}

/// Ground the latest user turn.
///
/// `core_search` is Core's `POST /ground/search` with this body (the caller
/// passes `crate::core`'s client, so Core's breaker is the one every Core
/// call shares); it is called at most once, and not at all when Ground in
/// Mongo answers instead. `person_token` is the signed-in person's own WorkOS
/// token, for Ground in Mongo through the Nyuchi API; `None` for an API key.
/// It goes to the Nyuchi API URL and nowhere else.
///
/// The only error is a [`ScopeRefusal`]: a decision a provider may not see
/// reached a provider call. That is a caller bug, never degraded quietly.
/// Everything else (Workers AI down, Core down, a scope mismatch) degrades to
/// an answer with fewer sources and says so.
#[allow(clippy::too_many_arguments)]
pub async fn ground<P, F, Fut>(
    p: &P,
    cfg: &Config,
    core_search: F,
    messages: &[Message],
    owner_entity_id: &str,
    decision: &ScopeResolution,
    language: Option<&str>,
    person_token: Option<&str>,
    // The caller will answer from Ground alone, so it is worth waiting for.
    extractive: bool,
    chosen: Option<Chosen<'_>>,
) -> Result<GroundResult, ScopeRefusal>
where
    P: Platform,
    F: FnOnce(Value) -> Fut,
    Fut: Future<Output = Result<Value, String>>,
{
    let (scope, destination) = (decision.scope, decision.destination);
    let Some(last_user) = messages.iter().rev().find(|m| m.role == Role::User) else {
        return Ok(GroundResult::ungrounded(false, false));
    };
    let question = last_user.content.as_str();

    // RULE 1, IN THE LEAK PATH.
    //
    // Embedding is inference. `AI.run` is a Cloudflare-hosted model, so
    // embedding a personal-scope question here would put the user's own words
    // through a third-party provider, upstream of Core's authoritative check,
    // which is the one place designed to catch exactly this.
    //
    // A `mind` destination therefore gets no edge embedding. Core falls back
    // to lexical-only retrieval, which is weaker ranking over the same public
    // corpus rather than a different corpus. Mind supplies its own vector,
    // computed on the device, when it ships.
    //
    // The question text still reaches Core. That is first-party Nyuchi
    // infrastructure, not a third-party inference provider, and Core already
    // stores the conversation, so this adds no exposure that rule 1 has not
    // already accepted.
    //
    // The same holds for a question the gateway's own rules say needs the
    // person's own information (`without_own_information`). The owner's rule
    // (shamwari#291) is that such a question is personal scope: Workers AI is
    // a third-party host, so it gets no edge embedding either, only Core's
    // keyword search.
    //
    // An embedding failure is an outage of Workers AI, which is exactly when
    // the lower rungs must still work. It degrades to the same keyword search
    // a mind destination gets: weaker ranking over the same corpus, never a
    // different one. Our own sites are read live, in parallel with everything
    // below, under their own short limit. Their search sees the question, so
    // they are asked only where a provider may see it: platform scope, cloud.
    let cloud_may_see = destination == Destination::Cloud && !decision.without_own_information;
    let ask_sites =
        cfg.own_sites.as_deref() == Some("on") && cloud_may_see && scope == Scope::Platform;
    if ask_sites {
        provider_scope(scope, destination)?;
    }
    let own_sites = async {
        if ask_sites {
            search_own_sites(p, question).await
        } else {
            vec![]
        }
    };

    // Weather and our other services (`live.rs`), under the same Rule 1 gate
    // and in parallel. Never fails.
    let live = async {
        if cloud_may_see && scope == Scope::Platform {
            ask_live(p, cfg, messages).await
        } else {
            LiveFacts::default()
        }
    };

    // What a built-in plugin's server knows (`plugin_lookup.rs`): the same
    // gate, in parallel. Never fails.
    let looked_up = async {
        if cloud_may_see && scope == Scope::Platform {
            ask_plugin_lookup(p, messages).await
        } else {
            vec![]
        }
    };

    // The question's vector, for the ranking of our own sites. That ranking
    // and the Ground search need nothing from each other, so neither waits.
    let (have_vector, question_vector) = oneshot::channel::<Option<Vec<f64>>>();
    let from_sites = async {
        let sites = own_sites.await;
        let vector = question_vector.await.ok().flatten();
        rank_own_sites(question, sites, vector.as_deref(), |texts| async move {
            provider_scope(scope, destination).map_err(|e| e.to_string())?;
            vectors(p, cfg, &texts).await
        })
        .await
    };

    let grounded = async {
        let mut embedding: Option<Vec<f64>> = None;
        if cloud_may_see {
            // A refusal is a caller bug, not "Workers AI is down": loud, never
            // a quiet fallback. Any other failure searches by keyword.
            match embed(p, cfg, question, decision).await? {
                Ok(v) => embedding = Some(v),
                Err(e) => {
                    console::warn(&format!("embedding unavailable, searching by keyword {e}"));
                }
            }
        }
        let _ = have_vector.send(embedding.clone());

        let top_k = js::number(cfg.ground_top_k.as_deref());
        // Core runs $rankFusion over the vector and lexical indexes and
        // applies the scope filter. It also logs the miss if there is one.
        let mut body = Map::new();
        body.insert("query".into(), json!(question));
        if let Some(e) = &embedding {
            body.insert("embedding".into(), json!(e));
        }
        body.insert("owner_entity_id".into(), json!(owner_entity_id));
        body.insert("scope".into(), json!(scope.as_str()));
        body.insert("destination".into(), json!(destination.as_str()));
        body.insert("language".into(), json!(language));
        body.insert("top_k".into(), js::number_json(top_k));
        // Core decides again from the same facts and may refuse (its checks
        // are authoritative; scope.rs is the fast path). The Nyuchi API takes
        // neither field: ground_search leaves them out.
        body.insert("granted_scopes".into(), json!(decision.grants));
        body.insert(
            "needs_own_information".into(),
            json!(decision.without_own_information),
        );

        // The Servers API when it is switched on (Core is retired, #266);
        // otherwise Mongo through the Nyuchi API for a signed-in person, and
        // Core last. All answer in the same shape and all make the Rule 1
        // checks again before they read anything (scope.rs is the fast path).
        let q = GroundQuery {
            query: question.to_owned(),
            embedding,
            owner_entity_id: owner_entity_id.to_owned(),
            scope: scope.as_str().to_owned(),
            destination: destination.as_str().to_owned(),
            language: language.map(str::to_owned),
            top_k,
            // No model may answer these, so Ground is the whole answer.
            ground_only: extractive
                || decision.without_own_information
                || destination == Destination::Mind,
        };
        let res = if servers_ground_configured(cfg) {
            servers_ground_search(p, cfg, &q)
                .await
                .map_err(|e| e.to_string())
        } else {
            match person_token.filter(|_| ground_store_configured(cfg, person_token)) {
                Some(token) => ground_search(p, cfg, &q, token)
                    .await
                    .map_err(|e| e.to_string()),
                None => core_search(Value::Object(body)).await,
            }
        };
        // Ungrounded is degraded, not broken. Answer anyway and say so.
        let found = res.and_then(|r| checked(&r, scope));
        Ok::<_, ScopeRefusal>(found)
    };

    let (from_sites, found, live, looked_up) =
        futures_util::future::join4(from_sites, grounded, live, looked_up).await;
    let (mut chunks, unavailable, core_needs) = match found? {
        Ok((chunks, needs)) => (chunks, false, needs),
        Err(e) => {
            console::warn(&format!("ground unavailable {e}"));
            (vec![], true, false)
        }
    };

    // Ground first (vetted, held passages), then what our own sites say now,
    // ranked against the question by meaning with the same embedding model
    // (the same gate applies: empty unless the cloud may see it).
    chunks.extend(from_sites);

    // A live fact is the direct answer to what was asked, so it goes first.
    // Then what a plugin's server says about it: asked only when the question
    // names that plugin's subject.
    chunks.splice(0..0, live.chunks.into_iter().chain(looked_up));

    // The project's repositories (`repositories.rs`), under the same Rule 1
    // gate, and only once Core has agreed that the question is not about the
    // person: which files are read would tell GitHub what was asked about.
    // When Core could not be asked, the reader is told, and leaves private
    // repositories alone. Extractive mode answers with vetted passages word
    // for word, which a repository's text is not.
    let may_read = cloud_may_see && scope == Scope::Platform && !extractive && !core_needs;
    let read = match chosen.filter(|_| may_read) {
        Some(c) => {
            Some(repository_context(p, c.auth, c.repositories, question, !unavailable).await)
        }
        None => None,
    };
    if let Some(read) = &read {
        chunks.extend(read.chunks.iter().cloned());
    }

    if chunks.is_empty() && live.notes.is_empty() {
        return Ok(GroundResult {
            repositories: read,
            ..GroundResult::ungrounded(unavailable, core_needs)
        });
    }
    let sources = sources(&chunks, &live.notes);
    Ok(GroundResult {
        system_prompt: format!("{BASE}\n\n{sources}"),
        sources,
        hit: !chunks.is_empty(),
        unavailable: chunks.is_empty() && unavailable,
        chunks,
        core_needs_own_information: core_needs,
        repositories: read,
    })
}

#[cfg(test)]
mod tests {
    //! `test/ground.test.ts`, `test/prompt-wording.test.ts` (the prompt) and
    //! the ground() cases of `test/scope-decision.test.ts`.
    //!
    //! ground() calls `AI.run` to embed the user's question. Embedding is
    //! inference, and `AI` is a Cloudflare-hosted model, so this is a rule-1
    //! surface even though it never looks like one: nothing here is named
    //! "provider" or "completion". The fake counts `AI.run` calls. That count
    //! is the test.
    use super::*;
    use crate::platform::HttpRequest;
    use crate::testing::{block_on, FakePlatform};
    use std::cell::RefCell;

    #[test]
    fn prompt_covers_local_context_and_requires_actual_weather_evidence() {
        assert!(BASE.contains("Africa and emerging markets"));
        assert!(BASE.contains("Zimbabwe is the first country, not the limit"));
        assert!(BASE.contains("informal trade"));
        assert!(BASE.contains("actual Mukoko Weather evidence"));
        assert!(BASE.contains("do not assume Zimbabwe for everyone"));
    }

    const SN_Q: &str = "Ndinobhadhara marii PAYE?";
    const PERSONAL_Q: &str = "How much PAYE do I owe on my salary?";
    const PLAIN_Q: &str = "What does section 48 of the Constitution say?";

    fn messages(q: &str) -> Vec<Message> {
        vec![Message::new(Role::User, q)]
    }

    fn chunk(scope: &str) -> Value {
        json!({
            "content": "Every person has the right to life.",
            "heading": "Section 48",
            "title": "Constitution of Zimbabwe",
            "authority": "Parliament of Zimbabwe",
            "resource_type": "legislation",
            "source_url": "https://example.invalid/constitution",
            "effective_from": "2013-05-22",
            "scope": scope,
        })
    }

    fn env() -> Config {
        Config {
            embedding_model: Some("@cf/baai/bge-m3".into()),
            ground_top_k: Some("6".into()),
            core_url: Some("https://core.example".into()),
            shamwari_core_token: Some("t".into()),
            ..Default::default()
        }
    }

    fn platform() -> FakePlatform {
        crate::ground_store::reset_ground_store_breaker();
        crate::own_sites::reset_own_site_breakers();
        let p = FakePlatform::new();
        p.on_ai(|_, _| Some(Ok(json!({ "data": [vec![0.1; 1024]] }))));
        p
    }

    fn resolution(scope: Scope, destination: Destination) -> ScopeResolution {
        ScopeResolution {
            scope,
            destination,
            grants: vec![Scope::Personal, Scope::Community, Scope::Platform],
            without_own_information: false,
        }
    }

    type Answer = dyn Fn(&Value) -> Result<Value, String>;

    /// A Core that records what it was sent and answers with `answer(body)`.
    struct Core {
        seen: RefCell<Vec<Value>>,
        answer: Box<Answer>,
    }

    impl Core {
        fn new(answer: impl Fn(&Value) -> Result<Value, String> + 'static) -> Self {
            Core {
                seen: RefCell::new(vec![]),
                answer: Box::new(answer),
            }
        }

        /// Core answers for the scope it was asked for, as the real one does.
        fn empty() -> Self {
            Core::new(|b| Ok(json!({ "chunks": [], "hit": false, "scope": b["scope"] })))
        }

        fn search(&self, body: Value) -> impl Future<Output = Result<Value, String>> + '_ {
            let out = (self.answer)(&body);
            self.seen.borrow_mut().push(body);
            async move { out }
        }

        fn calls(&self) -> usize {
            self.seen.borrow().len()
        }
    }

    fn run(
        p: &FakePlatform,
        cfg: &Config,
        core: &Core,
        q: &str,
        d: &ScopeResolution,
    ) -> Result<GroundResult, ScopeRefusal> {
        block_on(ground(
            p,
            cfg,
            |b| core.search(b),
            &messages(q),
            "e1",
            d,
            Some("sn"),
            None,
            false,
            None,
        ))
    }

    // ground() and the edge embedding

    #[test]
    fn embeds_on_cloudflare_for_a_cloud_destination() {
        let (p, core) = (platform(), Core::empty());
        run(
            &p,
            &env(),
            &core,
            SN_Q,
            &resolution(Scope::Platform, Destination::Cloud),
        )
        .unwrap();
        assert_eq!(p.ai_calls.borrow().len(), 1);
        let (model, input, options) = p.ai_calls.borrow()[0].clone();
        assert_eq!(model, "@cf/baai/bge-m3");
        assert_eq!(input, json!({ "text": [SN_Q] }));
        assert_eq!(options, None);
        assert_eq!(
            core.seen.borrow()[0]["embedding"].as_array().unwrap().len(),
            1024
        );
    }

    // THE REGRESSION. This ran unconditionally, so the moment
    // MIND_AVAILABLE=true stopped decideDestination throwing, every
    // personal-scope question was embedded by a third-party model, upstream
    // of Core's authoritative check, which is the one place designed to catch
    // it. docs/scaling-and-memory.md recorded this as fixed while it was not.
    #[test]
    fn never_embeds_on_cloudflare_for_a_mind_destination() {
        let (p, core) = (platform(), Core::empty());
        run(
            &p,
            &env(),
            &core,
            SN_Q,
            &resolution(Scope::Personal, Destination::Mind),
        )
        .unwrap();
        assert!(p.ai_calls.borrow().is_empty());
        assert!(core.seen.borrow()[0].get("embedding").is_none());
    }

    #[test]
    fn still_sends_the_query_text_to_core_which_is_first_party() {
        let (p, core) = (platform(), Core::empty());
        run(
            &p,
            &env(),
            &core,
            SN_Q,
            &resolution(Scope::Personal, Destination::Mind),
        )
        .unwrap();
        assert_eq!(core.seen.borrow()[0]["query"], SN_Q);
    }

    #[test]
    fn degrades_to_ungrounded_rather_than_failing_when_core_is_down() {
        let p = platform();
        let core = Core::new(|_| Err("core 500: boom".into()));
        let r = run(
            &p,
            &env(),
            &core,
            SN_Q,
            &resolution(Scope::Personal, Destination::Mind),
        )
        .unwrap();
        assert!(!r.hit);
        assert!(r.unavailable);
        assert!(r.system_prompt.contains("Shamwari"));
        assert_eq!(r.system_prompt, BASE);
    }

    // scope-decision.test.ts: "ground() refuses to embed for a decision a
    // provider may not see, and counts zero".
    #[test]
    fn refuses_to_embed_for_a_decision_a_provider_may_not_see_and_counts_zero() {
        let bad = ScopeResolution {
            scope: Scope::Personal,
            destination: Destination::Cloud,
            grants: vec![Scope::Personal],
            without_own_information: false,
        };
        for own_sites in [None, Some("on")] {
            let (p, core) = (platform(), Core::empty());
            let cfg = Config {
                own_sites: own_sites.map(str::to_owned),
                ..env()
            };
            let e = run(&p, &cfg, &core, PERSONAL_Q, &bad).unwrap_err();
            assert_eq!(e.scope, Scope::Personal);
            assert_eq!(
                p.ai_calls.borrow().len() + p.requests.borrow().len() + core.calls(),
                0
            );
        }
    }

    #[test]
    fn a_personal_looking_question_gets_no_edge_embedding_only_cores_keyword_search() {
        let (p, core) = (platform(), Core::empty());
        let d = ScopeResolution {
            without_own_information: true,
            ..resolution(Scope::Platform, Destination::Cloud)
        };
        let cfg = Config {
            own_sites: Some("on".into()),
            ..env()
        };
        run(&p, &cfg, &core, PERSONAL_Q, &d).unwrap();
        assert!(p.ai_calls.borrow().is_empty());
        assert!(p.requests.borrow().is_empty());
        assert_eq!(core.calls(), 1);
        let sent = core.seen.borrow()[0].clone();
        assert!(sent.get("embedding").is_none());
        // Core is told, so its own check (edge embedding refused) applies too.
        assert_eq!(sent["needs_own_information"], true);
    }

    #[test]
    fn sends_core_the_grants_and_its_own_view_so_core_decides_again_from_the_same_facts() {
        let (p, core) = (platform(), Core::empty());
        let d = ScopeResolution {
            scope: Scope::Platform,
            destination: Destination::Cloud,
            grants: vec![Scope::Community, Scope::Platform],
            without_own_information: true,
        };
        run(&p, &env(), &core, PERSONAL_Q, &d).unwrap();
        let sent = core.seen.borrow()[0].clone();
        assert_eq!(
            sent,
            json!({
                "query": PERSONAL_Q,
                "owner_entity_id": "e1",
                "scope": "platform",
                "destination": "cloud",
                "language": "sn",
                "top_k": 6,
                "granted_scopes": ["community", "platform"],
                "needs_own_information": true,
            })
        );
    }

    #[test]
    fn a_mind_destination_reaches_core_as_personal_and_mind() {
        let (p, core) = (platform(), Core::empty());
        run(
            &p,
            &env(),
            &core,
            PERSONAL_Q,
            &resolution(Scope::Personal, Destination::Mind),
        )
        .unwrap();
        let sent = core.seen.borrow()[0].clone();
        assert_eq!(
            (sent["scope"].clone(), sent["destination"].clone()),
            (json!("personal"), json!("mind"))
        );
        assert!(p.ai_calls.borrow().is_empty());
    }

    #[test]
    fn still_answers_when_the_embedding_model_is_down_by_keyword_search() {
        let p = FakePlatform::new();
        p.on_ai(|_, _| Some(Err("AI down".into())));
        let core = Core::new(|b| {
            Ok(json!({ "chunks": [chunk("platform")], "hit": true, "scope": b["scope"] }))
        });
        let r = run(
            &p,
            &env(),
            &core,
            PLAIN_Q,
            &resolution(Scope::Platform, Destination::Cloud),
        )
        .unwrap();
        assert!(r.hit);
        assert!(core.seen.borrow()[0].get("embedding").is_none());
        // An answer without a vector, too.
        let p = FakePlatform::new();
        p.on_ai(|_, _| Some(Ok(json!({ "data": [] }))));
        let core = Core::empty();
        run(
            &p,
            &env(),
            &core,
            PLAIN_Q,
            &resolution(Scope::Platform, Destination::Cloud),
        )
        .unwrap();
        assert!(core.seen.borrow()[0].get("embedding").is_none());
    }

    #[test]
    fn core_answering_for_a_different_scope_is_not_used_nothing_is_cited() {
        let mut payslip = chunk("personal");
        payslip["content"] = json!("PAYSLIP");
        let answers = [
            json!({ "chunks": [payslip.clone()], "hit": true, "scope": "personal" }),
            json!({ "chunks": [chunk("community")], "hit": true, "scope": "community" }),
            json!({ "chunks": [payslip], "hit": true, "scope": "platform" }),
            json!({ "chunks": [chunk("platform")], "hit": true }),
            json!({ "chunks": [null], "hit": true, "scope": "platform" }),
            json!({ "chunks": "x", "hit": true, "scope": "platform" }),
            json!(null),
        ];
        for answer in answers {
            let p = platform();
            let a = answer.clone();
            let core = Core::new(move |_| Ok(a.clone()));
            let r = run(
                &p,
                &env(),
                &core,
                PLAIN_Q,
                &resolution(Scope::Platform, Destination::Cloud),
            )
            .unwrap();
            assert!(!r.hit, "{answer}");
            assert!(r.unavailable);
            assert!(r.chunks.is_empty());
            assert!(!r.system_prompt.contains("PAYSLIP"));
            assert_eq!(core.calls(), 1, "one attempt: no retry as another scope");
        }
    }

    #[test]
    fn core_saying_the_question_needs_own_information_is_carried_and_only_true_counts() {
        for (v, want) in [
            (json!(true), true),
            (json!(false), false),
            (json!("true"), false),
            (json!(null), false),
        ] {
            let p = platform();
            let core = Core::new(move |b| {
                Ok(
                    json!({ "chunks": [chunk("platform")], "hit": true, "scope": b["scope"], "needs_own_information": v }),
                )
            });
            let r = run(
                &p,
                &env(),
                &core,
                PLAIN_Q,
                &resolution(Scope::Platform, Destination::Cloud),
            )
            .unwrap();
            assert_eq!(r.core_needs_own_information, want);
        }
    }

    #[test]
    fn cites_each_passage_with_title_heading_authority_date_and_link() {
        let p = platform();
        let core = Core::new(|b| {
            let mut bare = chunk("platform");
            bare["heading"] = json!(null);
            bare["authority"] = json!("");
            bare["effective_from"] = json!(null);
            bare["source_url"] = json!(null);
            bare["content"] = json!("Second.");
            Ok(json!({ "chunks": [chunk("platform"), bare], "hit": true, "scope": b["scope"] }))
        });
        let r = run(
            &p,
            &env(),
            &core,
            PLAIN_Q,
            &resolution(Scope::Platform, Destination::Cloud),
        )
        .unwrap();
        assert!(r.hit && !r.unavailable);
        assert_eq!(r.chunks.len(), 2);
        assert_eq!(
            r.system_prompt,
            format!(
                "{BASE}\n\n--- SOURCES ---\n\
                 [1] Constitution of Zimbabwe — Section 48 — Parliament of Zimbabwe (effective 2013-05-22)\n\
                 Link: https://example.invalid/constitution\n\
                 Every person has the right to life.\n\n\
                 [2] Constitution of Zimbabwe\nSecond.\n--- END SOURCES ---"
            )
        );
    }

    /// What `shamwari-live` answers, over a platform that has it bound.
    fn with_live(answer: Value) -> (FakePlatform, Config) {
        crate::live::reset_live_breaker();
        let p = platform();
        p.on_fn(move |r| {
            r.url.contains("shamwari-live").then(|| {
                Ok(crate::platform::HttpResponse {
                    status: 200,
                    headers: vec![],
                    body: answer.to_string(),
                })
            })
        });
        let cfg = Config {
            live_binding: true,
            ..env()
        };
        (p, cfg)
    }

    #[test]
    fn a_live_fact_goes_first_with_its_name_and_link_to_cite() {
        let fact = json!({ "title": "Weather in Harare", "content": "Today: 17°C to 23°C.", "authority": "Mukoko Weather", "url": "https://weather.mukoko.com/harare" });
        let (p, cfg) = with_live(json!({ "items": [fact], "notes": [] }));
        let core = Core::new(|_| Ok(json!({ "chunks": [chunk("platform")], "scope": "platform" })));
        let d = resolution(Scope::Platform, Destination::Cloud);
        let r = run(&p, &cfg, &core, "weather in Harare", &d).unwrap();
        assert!(r.hit);
        assert_eq!(r.chunks.len(), 2);
        assert!(r.sources.starts_with("--- SOURCES ---\n[1] Weather in Harare — Mukoko Weather\nLink: https://weather.mukoko.com/harare\nToday: 17°C to 23°C.\n\n[2] Constitution"));
    }

    #[test]
    fn a_live_note_is_passed_on_with_nothing_to_cite() {
        let (p, cfg) = with_live(json!({ "items": [], "notes": ["Ask which town."] }));
        let d = resolution(Scope::Platform, Destination::Cloud);
        let r = run(&p, &cfg, &Core::empty(), "will it rain", &d).unwrap();
        assert!(!r.hit && r.chunks.is_empty());
        assert_eq!(r.sources, "--- FOR THIS QUESTION ---\nAsk which town.");
        assert_eq!(r.system_prompt, format!("{BASE}\n\n{}", r.sources));
    }

    #[test]
    fn live_facts_are_never_asked_for_a_personal_or_a_community_question() {
        let (p, cfg) = with_live(json!({ "items": [], "notes": ["n"] }));
        let own = ScopeResolution {
            without_own_information: true,
            ..resolution(Scope::Platform, Destination::Cloud)
        };
        for d in [
            own,
            resolution(Scope::Personal, Destination::Mind),
            resolution(Scope::Community, Destination::Cloud),
        ] {
            run(&p, &cfg, &Core::empty(), "weather in Harare", &d).unwrap();
        }
        assert!(p.services.borrow().is_empty());
    }

    #[test]
    fn no_user_turn_is_ungrounded_and_asks_nobody() {
        let (p, core) = (platform(), Core::empty());
        let only_system = [Message::new(Role::System, "x")];
        let d = resolution(Scope::Platform, Destination::Cloud);
        let r = block_on(ground(
            &p,
            &env(),
            |b| core.search(b),
            &only_system,
            "e1",
            &d,
            None,
            None,
            false,
            None,
        ))
        .unwrap();
        assert_eq!(r, GroundResult::ungrounded(false, false));
        assert_eq!(core.calls() + p.ai_calls.borrow().len(), 0);
    }

    #[test]
    fn grounds_the_latest_user_turn() {
        let (p, core) = (platform(), Core::empty());
        let msgs = [
            Message::new(Role::User, "first"),
            Message::new(Role::User, "second"),
            Message::new(Role::Assistant, "third"),
        ];
        let d = resolution(Scope::Platform, Destination::Cloud);
        block_on(ground(
            &p,
            &env(),
            |b| core.search(b),
            &msgs,
            "e1",
            &d,
            None,
            None,
            false,
            None,
        ))
        .unwrap();
        assert_eq!(core.seen.borrow()[0]["query"], "second");
        assert_eq!(core.seen.borrow()[0]["language"], json!(null));
    }

    #[test]
    fn a_malformed_top_k_reaches_core_as_null_as_number_and_json_stringify_give() {
        let (p, core) = (platform(), Core::empty());
        let cfg = Config {
            ground_top_k: None,
            ..env()
        };
        run(
            &p,
            &cfg,
            &core,
            PLAIN_Q,
            &resolution(Scope::Platform, Destination::Cloud),
        )
        .unwrap();
        assert_eq!(core.seen.borrow()[0]["top_k"], json!(null));
    }

    #[test]
    fn the_persons_token_goes_only_to_the_nyuchi_api() {
        let p = platform();
        // No answer anywhere: every request is a network error.
        p.on_fn(|_: &HttpRequest| None);
        let cfg = Config {
            nyuchi_api_url: Some("https://api.example.com".into()),
            own_sites: Some("on".into()),
            ..env()
        };
        let core = Core::empty();
        let d = resolution(Scope::Platform, Destination::Cloud);
        // Every own site is asked too, and none of them sees the token.
        let r = block_on(ground(
            &p,
            &cfg,
            |b| core.search(b),
            &messages(PLAIN_Q),
            "e1",
            &d,
            None,
            Some("tok.en"),
            false,
            None,
        ))
        .unwrap();
        assert!(r.unavailable);
        for req in p.requests.borrow().iter() {
            let carries = req.headers.iter().any(|(_, v)| v.contains("tok.en"));
            assert_eq!(
                carries,
                req.url.starts_with("https://api.example.com/"),
                "{}",
                req.url
            );
        }
        assert_eq!(core.calls(), 0);
    }

    // test/prompt-wording.test.ts

    #[test]
    fn speaks_to_the_model_as_shamwari_directly() {
        let p = FakePlatform::new();
        p.on_ai(|_, _| Some(Err("down".into())));
        let core = Core::new(|_| Err("down".into()));
        let r = run(
            &p,
            &env(),
            &core,
            "what is vat",
            &resolution(Scope::Platform, Destination::Mind),
        )
        .unwrap();
        assert!(r.system_prompt.starts_with("You are Shamwari"));
    }

    #[test]
    fn never_hands_the_model_our_internal_vocabulary_to_repeat_back_to_people() {
        let told: String = BASE
            .split('\n')
            .filter(|l| !l.starts_with("- Never mention"))
            .collect::<Vec<_>>()
            .join("\n");
        let ground = regex::Regex::new(r"\bGround\b").unwrap();
        let context = regex::Regex::new(r"(?i)\bcontext\b").unwrap();
        assert!(!ground.is_match(&told));
        assert!(!context.is_match(&told));
    }

    #[test]
    fn asks_for_short_answers_fit_for_a_small_screen_without_tables_or_headings() {
        assert!(BASE.contains("about 150 words at most"));
        assert!(BASE.contains("No tables and no headings"));
    }

    #[test]
    fn keeps_the_disclaimer_to_law_fees_and_procedures_at_the_end_never_for_everyday_talk() {
        assert!(BASE.contains("end with one short line"));
        assert!(BASE.contains("Say nothing about sources for everyday conversation"));
    }

    #[test]
    fn still_forbids_invented_law() {
        assert!(BASE.contains(
            "Never invent an Act, section number, statutory instrument, fee, rate or date"
        ));
    }
}
