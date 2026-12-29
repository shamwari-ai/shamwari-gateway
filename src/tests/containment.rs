//! One part failing must not take the chat with it (`containment.test.ts`).
//! Each case breaks one thing the gateway leans on, so that it fails or never
//! answers, and asks a question. What these fail on: a dependency reached
//! without a guard or a time limit, on the way to an answer or after it.

use super::world::*;
use crate::testing::Fault;
use serde_json::json;

const Q: &str = "What does section 48 say?";
/// The web chat sends a key with every question, so that store is on the way
/// to every answer too.
const KEY: [(&str, &str); 1] = [("idempotency-key", "q1")];

#[test]
fn one_part_failing_leaves_the_answer_standing() {
    for part in [
        "kv_get",
        "kv_put",
        "kv_delete",
        "secret_store_get",
        "queue_send",
        "embedding",
    ] {
        for fault in [Fault::Fails, Fault::Hangs] {
            for stream in [false, true] {
                let w = World::new();
                w.p.fake.break_part(part, fault);
                // With no saved copy to read, the key service is asked.
                w.p.fake.on(
                    "https://core.example/auth/verify",
                    200,
                    r#"{"api_key_id":"k1","owner_entity_id":"e1","owner_person_id":null,"key_type":"standard","tier":"community","monthly_token_cap":100000}"#,
                );
                let r = w.chat_with(Q, json!({ "stream": stream }), &KEY);
                let case = format!("{part} {fault:?} stream={stream}: {}", r.body);
                assert_eq!(r.status, 200, "{case}");
                assert!(r.body.contains("generated"), "{case}");
                assert!(!r.body.contains("server_error"), "{case}");
                if stream {
                    assert!(r.body.trim_end().ends_with("data: [DONE]"), "{case}");
                }
            }
        }
    }
}

#[test]
fn a_broken_cache_never_lets_a_key_in() {
    for fault in [Fault::Fails, Fault::Hangs] {
        let w = World::new();
        w.p.fake.break_part("kv_get", fault);
        w.p.fake.break_part("kv_put", fault);
        let refused = r#"{"detail":{"error":"invalid_key"}}"#;
        w.p.fake
            .on("https://core.example/auth/verify", 401, refused);
        let r = w.chat(Q, json!({}));
        assert_eq!(r.status, 401, "{fault:?} {}", r.body);
    }
}
