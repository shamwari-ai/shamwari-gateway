//! Port of `shamwari/gateway/src/agentic.ts`: the factory, or agentic, path
//! (shamwari#429).
//!
//! The public chat stays a grounded chat: Ground writes the system prompt, a
//! caller's system turns are dropped, and tools are refused. Tools,
//! `tool_choice` and a caller's system prompt count only for a caller who may
//! do build-mode work:
//!
//! - `X-Shamwari-Channel: factory` (the Factory Worker sets it; the container
//!   it runs cannot), or
//! - an API key that holds `factory:run` or `agents:build`.
//!
//! The scope gate still runs first. Personal scope, and a question that needs
//! the person's own information, reach no model on this path either, so tools
//! are no way to pull personal content through Cloud.

use crate::http::Req;
use crate::lang::js;
use crate::types::{AuthContext, Message, Role, Scope};
use serde_json::Value;

/// `X-Shamwari-Channel`: where the traffic comes from.
pub const CHANNEL_HEADER: &str = "x-shamwari-channel";
pub const FACTORY_CHANNEL: &str = "factory";
/// What a key must hold (either is enough).
pub const AGENTIC_CAPABILITIES: [&str; 2] = ["factory:run", "agents:build"];

pub const TOOLS_MAX: usize = 128;
pub const TOOL_NAME_MAX: usize = 64;

pub fn is_factory_channel(req: &Req) -> bool {
    req.header(CHANNEL_HEADER)
        .is_some_and(|c| c.trim().eq_ignore_ascii_case(FACTORY_CHANNEL))
}

/// Whether this caller may use tools. The data scope must be `platform`
/// already: a key for community data stays on the public chat.
pub fn agentic_allowed(req: &Req, auth: &AuthContext, scope: Scope) -> bool {
    let held = auth.capabilities.as_deref().unwrap_or_default();
    let holds_one = held
        .iter()
        .any(|h| AGENTIC_CAPABILITIES.contains(&h.as_str()));
    scope == Scope::Platform && (is_factory_channel(req) || holds_one)
}

/// A caller's message in the shape the rest of the gateway reads: a role it
/// knows, and `content` as text (empty when it is anything else). `None`: not
/// a message. Fields that are not named here go no further.
fn normalize_message(raw: &Value) -> Option<Message> {
    let role = match raw.get("role")?.as_str()? {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => return None,
    };
    let text = |k: &str| raw.get(k).and_then(Value::as_str).map(str::to_owned);
    Some(Message {
        role,
        content: text("content").unwrap_or_default(),
        name: text("name"),
        tool_call_id: text("tool_call_id"),
        tool_calls: raw.get("tool_calls").and_then(Value::as_array).cloned(),
    })
}

/// The whole list, or `None` when one of them is not a message.
pub fn normalize_messages(raw: &[Value]) -> Option<Vec<Message>> {
    raw.iter().map(normalize_message).collect()
}

/// Whether the request is for more than an answer in words. An empty `tools`
/// list and a `tool_choice` of `none` or `auto` ask for nothing.
pub fn wants_tools(tools: Option<&Value>, choice: Option<&Value>, messages: &[Message]) -> bool {
    tools.is_some_and(|t| t.as_array().is_none_or(|a| !a.is_empty()))
        || choice.is_some_and(|c| !asks_nothing(c))
        || messages
            .iter()
            .any(|m| m.role == Role::Tool || m.tool_calls.as_deref().is_some_and(|c| !c.is_empty()))
}

fn asks_nothing(choice: &Value) -> bool {
    matches!(choice.as_str(), Some("none" | "auto"))
}

/// Checks `tools` and `tool_choice` for a caller who may use them, and gives
/// the tools to send. No tools at all is fine: the caller's system prompt may
/// be all that is wanted. `Err` is the code of the 400.
pub fn parse_tools<'a>(
    tools: Option<&'a Value>,
    choice: Option<&Value>,
) -> Result<&'a [Value], &'static str> {
    const TOOLS: &str = "invalid_tools";
    const CHOICE: &str = "invalid_tool_choice";
    let Some(tools) = tools.filter(|t| !t.is_null()) else {
        return match choice {
            Some(c) if !asks_nothing(c) => Err(CHOICE),
            _ => Ok(&[]),
        };
    };
    let list = tools.as_array().ok_or(TOOLS)?;
    if list.len() > TOOLS_MAX || !list.iter().all(valid_tool) {
        return Err(TOOLS);
    }
    if choice.is_some_and(|c| !valid_choice(c)) {
        return Err(CHOICE);
    }
    Ok(list)
}

fn valid_tool(tool: &Value) -> bool {
    tool.get("type").is_none_or(is_function)
        && tool
            .pointer("/function/name")
            .and_then(Value::as_str)
            .is_some_and(|n| !js::trim(n).is_empty() && js::len(n) <= TOOL_NAME_MAX)
}

fn is_function(kind: &Value) -> bool {
    kind.as_str() == Some("function")
}

fn valid_choice(choice: &Value) -> bool {
    asks_nothing(choice)
        || choice.as_str() == Some("required")
        || (choice.get("type").is_some_and(is_function)
            && ["/function/name", "/name"]
                .iter()
                .any(|at| choice.pointer(at).is_some_and(Value::is_string)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::world::auth;
    use serde_json::json;

    fn req(channel: Option<&str>) -> Req {
        Req {
            method: "POST".into(),
            url: "https://gw.example/".into(),
            headers: channel
                .map(|c| (CHANNEL_HEADER.to_owned(), c.to_owned()))
                .into_iter()
                .collect(),
            body: String::new(),
        }
    }

    fn holding(capability: &str) -> AuthContext {
        AuthContext {
            capabilities: Some(vec![capability.into()]),
            ..auth()
        }
    }

    #[test]
    fn the_factory_channel_or_a_key_that_holds_it_on_platform_scope() {
        let (factory, plain) = (req(Some("Factory")), req(None));
        assert!(agentic_allowed(&factory, &auth(), Scope::Platform));
        for c in AGENTIC_CAPABILITIES {
            assert!(agentic_allowed(&plain, &holding(c), Scope::Platform));
        }
        assert!(!agentic_allowed(&plain, &auth(), Scope::Platform));
        assert!(!agentic_allowed(&plain, &holding("admin"), Scope::Platform));
        assert!(!agentic_allowed(
            &req(Some("pwa")),
            &auth(),
            Scope::Platform
        ));
        for scope in [Scope::Community, Scope::Personal] {
            assert!(!agentic_allowed(&factory, &holding("factory:run"), scope));
        }
    }

    #[test]
    fn tools_a_choice_that_needs_one_and_tool_turns_are_a_tool_request() {
        let none: &[Message] = &[];
        assert!(!wants_tools(None, None, none));
        assert!(!wants_tools(Some(&json!([])), Some(&json!("auto")), none));
        assert!(wants_tools(Some(&json!([{}])), None, none));
        assert!(wants_tools(Some(&json!("x")), None, none));
        assert!(wants_tools(Some(&Value::Null), None, none));
        assert!(wants_tools(None, Some(&json!("required")), none));
        assert!(wants_tools(None, Some(&Value::Null), none));
        let turns = |v: Value| normalize_messages(v.as_array().unwrap()).unwrap();
        for v in [
            json!([{ "role": "tool", "content": "ok", "tool_call_id": "c1" }]),
            json!([{ "role": "assistant", "content": null, "tool_calls": [{ "id": "c1" }] }]),
        ] {
            assert!(wants_tools(None, None, &turns(v)));
        }
        let empty = json!([{ "role": "assistant", "content": "hi", "tool_calls": [] }]);
        assert!(!wants_tools(None, None, &turns(empty)));
    }

    #[test]
    fn a_malformed_list_or_choice_is_named() {
        let named = |n: &str| json!([{ "type": "function", "function": { "name": n } }]);
        let good = named("write_file");
        for choice in [
            json!("none"),
            json!("auto"),
            json!("required"),
            json!({ "type": "function", "function": { "name": "write_file" } }),
            json!({ "type": "function", "name": "write_file" }),
        ] {
            assert_eq!(parse_tools(Some(&good), Some(&choice)).unwrap().len(), 1);
        }
        for choice in [
            json!("sometimes"),
            json!(null),
            json!({ "type": "function" }),
            json!({ "name": "write_file" }),
        ] {
            let got = parse_tools(Some(&good), Some(&choice));
            assert_eq!(got, Err("invalid_tool_choice"), "{choice}");
        }
        for tools in [
            json!({}),
            json!([null]),
            json!([{ "type": "function" }]),
            json!([{ "type": "web_search", "function": { "name": "x" } }]),
            named(" "),
            named(&"n".repeat(TOOL_NAME_MAX + 1)),
            Value::Array(vec![good[0].clone(); TOOLS_MAX + 1]),
        ] {
            assert_eq!(parse_tools(Some(&tools), None), Err("invalid_tools"));
        }
        assert_eq!(parse_tools(None, None), Ok(&[][..]));
        assert_eq!(parse_tools(Some(&Value::Null), None), Ok(&[][..]));
        let required = json!("required");
        assert_eq!(
            parse_tools(None, Some(&required)),
            Err("invalid_tool_choice")
        );
    }

    #[test]
    fn only_known_fields_of_a_message_go_on() {
        let raw = json!([{ "role": "tool", "content": 7, "tool_call_id": "c1", "x": 1 }]);
        let out = normalize_messages(raw.as_array().unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&out).unwrap(),
            json!([{ "role": "tool", "content": "", "tool_call_id": "c1" }])
        );
        for bad in [json!([{ "role": "developer" }]), json!(["hi"]), json!([{}])] {
            assert!(normalize_messages(bad.as_array().unwrap()).is_none());
        }
    }
}
