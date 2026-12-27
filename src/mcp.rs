//! First-party MCP catalog, ported from the Shamwari gateway.
//! Authentication and explicit allowlists are independent: a signed-in
//! person receives only the tools assigned to that server. This module
//! advertises capabilities; it never forwards arguments or credentials.

use crate::auth::{auth_failure, authenticate, AuthResult};
use crate::config::Config;
use crate::gateway::Handled;
use crate::http::{Req, Resp};
use crate::platform::Platform;
use crate::types::AuthContext;
use crate::workos::WORKOS_KEY_TYPE;
use serde_json::{json, Value};

struct Server {
    id: &'static str,
    name: &'static str,
    summary: &'static str,
    url: &'static str,
    sign_in_required: bool,
    public_tools: &'static [&'static str],
    signed_in_tools: &'static [&'static str],
}

const SERVERS: &[Server] = &[
    Server {
        id: "kweli",
        name: "Kweli",
        summary: "Businesses, places and verification on the Mukoko trust ladder.",
        url: "https://kweli.mukoko.com/mcp",
        sign_in_required: false,
        public_tools: &[
            "kweli_get_task_status",
            "kweli_get_task_records",
            "kweli_list_recent_places",
            "kweli_compute_pluscode",
            "kweli_overpass_lookup",
            "kweli_resolve_hierarchy",
            "kweli_list_geo_areas",
            "kweli_search_places",
            "kweli_get_place",
            "kweli_get_organization",
            "kweli_get_verification",
            "kweli_get_open_stats",
        ],
        signed_in_tools: &[],
    },
    Server {
        id: "news",
        name: "Mukoko News",
        summary: "Pan-African news: briefings, stories, sources and articles.",
        url: "https://news.mukoko.com/mcp",
        sign_in_required: false,
        public_tools: &[
            "news_get_briefing",
            "news_track_story",
            "news_get_location_news",
            "news_compare_locations",
            "news_get_source_view",
            "news_find_stories",
            "news_get_article",
            "news_list_categories",
            "news_list_sources",
            "news_get_stats",
            "news_get_trending_analytics",
            "news_detect_surge",
            "news_get_content_analytics",
            "get_briefing",
            "track_story",
            "get_location_news",
            "compare_locations",
            "get_source_view",
            "find_stories",
            "get_article",
            "list_categories",
            "list_sources",
            "get_stats",
            "get_trending_analytics",
            "detect_surge",
            "get_content_analytics",
        ],
        signed_in_tools: &["news_get_my_feed", "get_my_feed"],
    },
    Server {
        id: "weather",
        name: "Mukoko Weather",
        summary: "Weather intelligence for Zimbabwe: forecasts, frost and farming advice.",
        url: "https://weather.mukoko.com/mcp",
        sign_in_required: false,
        public_tools: &[
            "weather_get_current",
            "weather_get_forecast",
            "weather_get_hourly",
            "weather_search_places",
            "weather_get_alerts",
            "get_current",
            "get_forecast",
            "search",
        ],
        signed_in_tools: &[],
    },
    Server {
        id: "events",
        name: "Mukoko Events",
        summary: "Events discovery. Needs Mukoko sign-in.",
        url: "https://events.mukoko.com/mcp",
        sign_in_required: true,
        public_tools: &[],
        signed_in_tools: &[
            "events_search",
            "events_get",
            "events_list",
            "search_events",
            "get_event",
            "list_events",
            "events_get_event",
            "events_list_events",
        ],
    },
    Server {
        id: "mzizi",
        name: "Mzizi",
        summary: "Design-system search. Free lookups need no account; Fundi needs sign-in.",
        url: "https://mcp.mzizi.dev/mcp",
        sign_in_required: false,
        public_tools: &["mzizi_search"],
        signed_in_tools: &[],
    },
    Server {
        id: "docs",
        name: "Shamwari Docs",
        summary: "Search the Shamwari documentation.",
        url: "https://docs.shamwari.ai/mcp",
        sign_in_required: false,
        public_tools: &["search_shamwari", "query_docs_filesystem_shamwari"],
        signed_in_tools: &[],
    },
    Server {
        id: "github",
        name: "Shamwari GitHub",
        summary: "GitHub reviews and issues. Needs Mukoko sign-in.",
        url: "https://github.shamwari.ai/mcp",
        sign_in_required: true,
        public_tools: &[],
        signed_in_tools: &[
            "shamwari_whoami",
            "shamwari_list_pull_requests",
            "shamwari_get_pull_request",
            "shamwari_get_pull_request_diff",
            "shamwari_list_issues",
            "shamwari_get_issue",
        ],
    },
];

fn allowed_tools(server: &Server, signed_in: bool) -> Vec<&'static str> {
    if server.sign_in_required && !signed_in {
        return Vec::new();
    }
    let mut tools = server.public_tools.to_vec();
    if signed_in {
        tools.extend_from_slice(server.signed_in_tools);
    }
    tools
}

/// The same catalog shape as the TypeScript Worker. This reads no user data
/// and does not initiate MCP connections. POST dispatch is a separate port.
pub fn catalog(signed_in: bool) -> Value {
    let servers: Vec<Value> = SERVERS
        .iter()
        .map(|server| {
            json!({
                "id": server.id,
                "name": server.name,
                "summary": server.summary,
                "url": server.url,
                "auth": if server.sign_in_required { "mukoko" } else { "public" },
                "signed_in_required": server.sign_in_required,
                "tools": allowed_tools(server, signed_in),
            })
        })
        .collect();
    json!({ "servers": servers })
}

async fn rate_limit<P: Platform>(p: &P, auth: &AuthContext) -> Result<Option<Resp>, String> {
    // Same best-effort fixed-window budget as the TypeScript gateway.
    // KV read/modify/write is not atomic; no claim of strict enforcement.
    let seconds = p.now_ms() / 1000;
    let caller = auth.owner_person_id.as_deref().unwrap_or(&auth.api_key_id);
    let key = format!("mcp:{caller}:{}", seconds / 60);
    let used = p
        .kv_get(&key)
        .await?
        .and_then(|n| n.parse::<u32>().ok())
        .unwrap_or(0);
    if used >= 30 {
        let mut res = Resp::json(&json!({ "error": "rate_limited" }), 429);
        res.set_header("retry-after", &(60 - seconds % 60).to_string());
        return Ok(Some(res));
    }
    p.kv_put(&key, &(used + 1).to_string(), Some(120)).await?;
    Ok(None)
}

pub async fn handle_list<P: Platform>(p: &P, cfg: &Config, req: &Req) -> Handled {
    let auth = match authenticate(p, cfg, req).await {
        AuthResult::Ok(auth) => auth,
        other => return Ok(auth_failure(&other)),
    };
    if let Some(res) = rate_limit(p, &auth).await? {
        return Ok(res);
    }
    Ok(Resp::json(&catalog(auth.key_type == WORKOS_KEY_TYPE), 200))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{block_on, FakePlatform};

    #[test]
    fn signed_in_catalog_has_only_explicit_read_tools() {
        let public = catalog(false);
        let signed = catalog(true);
        let public_servers = public["servers"].as_array().unwrap();
        let signed_servers = signed["servers"].as_array().unwrap();
        assert_eq!(public_servers.len(), 7);
        for (a, b) in public_servers.iter().zip(signed_servers) {
            assert_eq!(a["id"], b["id"]);
            if a["signed_in_required"] == true {
                assert_eq!(a["tools"], json!([]));
            }
            let server = SERVERS.iter().find(|s| a["id"] == s.id).unwrap();
            assert_eq!(b["tools"], json!(allowed_tools(server, true)));
        }
        let github = signed_servers.iter().find(|s| s["id"] == "github").unwrap();
        let tools = github["tools"].as_array().unwrap();
        assert!(tools.contains(&json!("shamwari_get_pull_request")));
        assert!(!tools.contains(&json!("shamwari_create_pull_request")));
        assert!(!tools.contains(&json!("unlisted_tool")));
    }

    #[test]
    fn route_requires_auth_without_contacting_any_plugin() {
        let p = FakePlatform::new();
        let req = Req {
            method: "GET".into(),
            url: "https://api.shamwari.ai/v1/mcp".into(),
            ..Default::default()
        };
        let res = block_on(crate::router::handle(&p, &Config::default(), req));
        assert_eq!(res.status, 401);
        assert!(p.requests.borrow().is_empty());
    }

    #[test]
    fn rate_budget_is_per_caller_and_resets_next_window() {
        let p = FakePlatform::new();
        let mut auth = AuthContext {
            api_key_id: "first".into(),
            owner_entity_id: "entity".into(),
            owner_person_id: None,
            key_type: "standard".into(),
            tier: "community".into(),
            monthly_token_cap: 1,
            scopes: None,
            training_consent: None,
        };
        for _ in 0..30 {
            assert!(block_on(rate_limit(&p, &auth)).unwrap().is_none());
        }
        let res = block_on(rate_limit(&p, &auth)).unwrap().unwrap();
        assert_eq!(res.status, 429);
        auth.api_key_id = "second".into();
        assert!(block_on(rate_limit(&p, &auth)).unwrap().is_none());
        auth.api_key_id = "first".into();
        *p.now.borrow_mut() += 60_000;
        assert!(block_on(rate_limit(&p, &auth)).unwrap().is_none());
    }
}
