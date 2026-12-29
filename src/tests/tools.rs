//! Tools and a caller's system prompt (`agentic.test.ts`), what an earlier
//! personal question may reach (`scope-decision.test.ts`), and how much of a
//! conversation travels (`limits.test.ts`).

use super::world::*;
use crate::http::Resp;
use crate::limits::{MAX_MESSAGES, MAX_MESSAGE_CHARS};
use serde_json::{json, Value};

const TASK: &str = "Add a README to this repository.";
const OWN_PROMPT: &str = "You are OpenCode. Use tools to edit the repo.";
const FACTORY: &[(&str, &str)] = &[("X-Shamwari-Channel", "factory")];

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": { "name": "write_file", "description": "Write a file", "parameters": { "type": "object" } },
    }])
}

fn call() -> Value {
    json!({
        "id": "call_1",
        "type": "function",
        "function": { "name": "write_file", "arguments": "{\"path\":\"README.md\"}" },
    })
}

fn task(extra: Value) -> Value {
    let mut body = json!({ "messages": [
        { "role": "system", "content": OWN_PROMPT },
        { "role": "user", "content": TASK },
    ] });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

fn send(w: &World, body: &Value, headers: &[(&str, &str)]) -> Resp {
    w.post_with("/v1/chat/completions", body, headers)
}

/// A model that asks to call a tool, and says nothing.
fn calling() -> World {
    let w = World::new();
    {
        let mut s = w.settings();
        s.answer = String::new();
        s.tool_calls = vec![call()];
    }
    w
}

#[test]
fn the_public_chat_refuses_tools_and_asks_nobody() {
    let w = World::new();
    let with_tool_turn = json!({ "messages": [
        { "role": "user", "content": TASK },
        { "role": "assistant", "content": "", "tool_calls": [call()] },
        { "role": "tool", "content": "wrote README.md", "tool_call_id": "call_1" },
    ] });
    for body in [
        task(json!({ "tools": tools(), "tool_choice": "auto" })),
        task(json!({ "tool_choice": "required" })),
        with_tool_turn,
    ] {
        for headers in [&[][..], &[("X-Shamwari-Channel", "pwa")]] {
            let r = send(&w, &body, headers);
            assert_eq!(r.status, 403, "{body}");
            assert_eq!(r.body_json()["error"], "agentic_scope_required");
        }
    }
    assert_eq!(w.touched(), 0);
}

#[test]
fn the_public_chat_keeps_grounds_prompt_and_drops_the_callers() {
    let w = World::new();
    assert_eq!(send(&w, &task(json!({ "tools": [] })), &[]).status, 200);
    let sent = &w.completions()[0].1;
    let prompt = sent["messages"][0]["content"].as_str().unwrap();
    assert!(prompt.contains("You are Shamwari"), "{prompt}");
    assert_eq!(sent["messages"].as_array().unwrap().len(), 2);
    assert!(!sent.to_string().contains("OpenCode"));
    assert!(sent.get("tools").is_none());
}

#[test]
fn the_factory_gets_its_tools_its_prompt_and_the_call_and_nothing_is_kept() {
    let w = calling();
    let body = task(json!({ "tools": tools(), "tool_choice": "auto" }));
    let r = send(&w, &body, FACTORY);
    assert_eq!(r.status, 200, "{r:?}");
    let sent = &w.completions()[0].1;
    assert_eq!(sent["tools"], tools());
    assert_eq!(sent["tool_choice"], "auto");
    assert_eq!(sent["messages"], body["messages"]);
    let choice = &r.body_json()["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(
        choice["message"],
        json!({ "role": "assistant", "content": "", "tool_calls": [call()] })
    );
    assert!(w.doc("conversations").is_none());
    assert!(w.doc("usageEvents").is_some());
}

#[test]
fn a_key_that_holds_either_capability_may_use_tools_and_a_community_one_may_not() {
    for c in ["factory:run", "agents:build"] {
        let w = calling();
        w.auth_with(|a| a.capabilities = Some(vec![c.into()]));
        let body = task(json!({ "tools": tools(), "tool_choice": "required" }));
        assert_eq!(send(&w, &body, &[]).status, 200, "{c}");
        assert_eq!(w.completions()[0].1["tool_choice"], "required");

        w.auth_with(|a| {
            a.capabilities = Some(vec![c.into()]);
            a.scopes = Some(vec![crate::types::Scope::Community]);
        });
        let r = send(&w, &body, FACTORY);
        assert_eq!(r.body_json()["error"], "agentic_scope_required", "{c}");
    }
}

#[test]
fn an_agents_tool_results_go_back_to_the_model_as_they_were_sent() {
    let w = World::new();
    let turns = json!([
        { "role": "system", "content": OWN_PROMPT },
        // Only the latest two questions are the gate's; an agent's thread is whole.
        { "role": "user", "content": PERSONAL_Q },
        { "role": "user", "content": TASK },
        { "role": "assistant", "content": "", "tool_calls": [call()] },
        { "role": "tool", "content": "wrote README.md", "tool_call_id": "call_1" },
        { "role": "user", "content": "Now add a licence." },
    ]);
    let r = send(&w, &json!({ "messages": turns, "tools": tools() }), FACTORY);
    assert_eq!(r.status, 200, "{r:?}");
    assert_eq!(w.completions()[0].1["messages"], turns);
}

#[test]
fn the_fallback_gets_the_tools_too_and_a_call_from_it_is_an_answer() {
    let w = calling();
    w.settings().gateway_fails = true;
    let r = send(&w, &task(json!({ "tools": tools() })), FACTORY);
    let b = r.body_json();
    assert_eq!(b["shamwari"]["inference_path"], "workers-ai");
    assert_eq!(b["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(b["choices"][0]["message"]["tool_calls"], json!([call()]));
}

#[test]
fn a_personal_question_reaches_no_model_with_tools_or_without() {
    let w = calling();
    let r = w.chat_with(
        PERSONAL_Q,
        json!({ "tools": tools(), "stream": true }),
        FACTORY,
    );
    assert_eq!(r.status, 200);
    assert!(w.completions().is_empty());
}

#[test]
fn a_malformed_tool_list_is_a_400_and_a_retry_with_other_tools_is_not_a_retry() {
    let w = World::new();
    for (extra, code) in [
        (
            json!({ "tools": [{ "type": "function" }] }),
            "invalid_tools",
        ),
        (
            json!({ "tools": tools(), "tool_choice": "sometimes" }),
            "invalid_tool_choice",
        ),
    ] {
        let r = send(&w, &task(extra), FACTORY);
        assert_eq!(r.status, 400);
        assert_eq!(r.body_json()["error"], code);
    }
    assert_eq!(w.touched(), 0);

    let keyed = &[FACTORY[0], ("Idempotency-Key", "same-key-1")];
    let first = task(json!({ "tools": tools() }));
    assert_eq!(send(&w, &first, keyed).status, 200);
    assert_eq!(
        send(&w, &first, keyed).header("idempotent-replayed"),
        Some("true")
    );
    assert_eq!(send(&w, &task(json!({})), keyed).status, 422);
}

#[test]
fn an_earlier_personal_question_is_not_sent_later_as_history() {
    let w = World::new();
    let body = json!({ "messages": [
        { "role": "user", "content": PERSONAL_Q },
        { "role": "assistant", "content": "From the cited source" },
        { "role": "user", "content": PLAIN_Q },
        { "role": "assistant", "content": "The right to life." },
        { "role": "user", "content": LIFE_Q },
    ] });
    assert_eq!(send(&w, &body, &[]).status, 200);
    let sent = &w.completions()[0].1["messages"];
    let said: Vec<&str> = sent
        .as_array()
        .unwrap()
        .iter()
        .skip(1)
        .map(|m| m["content"].as_str().unwrap())
        .collect();
    assert_eq!(said, [PLAIN_Q, "The right to life.", LIFE_Q]);
}

#[test]
fn a_question_that_is_too_large_is_a_413_and_a_long_thread_is_cut() {
    let w = World::new();
    let r = w.chat(&"y".repeat(MAX_MESSAGE_CHARS + 1), json!({}));
    assert_eq!(r.status, 413);
    assert_eq!(
        r.body_json(),
        json!({ "error": "message_too_large", "max": MAX_MESSAGE_CHARS })
    );
    assert_eq!(w.touched(), 0);

    let mut turns: Vec<Value> = (0..60)
        .map(|i| json!({ "role": if i % 2 == 0 { "user" } else { "assistant" }, "content": format!("turn {i}") }))
        .collect();
    turns.push(json!({ "role": "user", "content": PLAIN_Q }));
    assert_eq!(send(&w, &json!({ "messages": turns }), &[]).status, 200);
    let sent = w.completions()[0].1["messages"].as_array().unwrap().clone();
    assert!(sent.len() <= MAX_MESSAGES + 1);
    assert_eq!(sent.last().unwrap()["content"], PLAIN_Q);
}
