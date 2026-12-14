// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_global_router::affinity::{AffinityBinding, AffinityError, AffinityKey};
use serde_json::{Value, json};

/// How long Cosmos DB keeps an item after it expires, before its TTL deletes
/// it. The tracker replaces an expired binding by its revision, so the item
/// must stay readable past `expiresAt`; the TTL only cleans up.
const CLEANUP_AFTER_EXPIRY_SECS: u64 = 24 * 60 * 60;

/// The item's id, which is also its partition key. A full BLAKE3 digest over
/// length-prefixed UTF-8 fields; the derivation context and prefix are part
/// of the v1 storage schema and must stay stable. Cosmos DB ids may not
/// contain `/`, `\`, `?` or `#`, so the prefix uses `-`.
pub(crate) fn id(key: &AffinityKey) -> String {
    let mut hasher = blake3::Hasher::new_derive_key("dynamo.global_router.affinity.v1");
    for part in [
        &*key.scope,
        &key.tenant,
        &key.session,
        &key.model,
        &*key.policy,
    ] {
        hasher.update(&(part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    format!("affinity-v1-{}", hasher.finalize().to_hex())
}

pub(crate) fn encode(key: &AffinityKey, binding: &AffinityBinding) -> Value {
    let lifetime = binding.expires_at.saturating_sub(binding.updated_at);
    json!({
        "id": id(key),
        "schemaVersion": 1,
        "poolId": binding.pool.as_str(),
        "revision": binding.revision,
        "updatedAt": binding.updated_at,
        "expiresAt": binding.expires_at,
        // Seconds after this write; ignored unless the container enables TTL.
        "ttl": lifetime.saturating_add(CLEANUP_AFTER_EXPIRY_SECS),
    })
}

pub(crate) fn decode(item: &Value) -> Result<AffinityBinding, AffinityError> {
    let invalid = |field: &str| AffinityError::InvalidRecord(format!("missing or invalid {field}"));
    let number = |field: &str| {
        item.get(field)
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid(field))
    };
    let string = |field: &str| {
        item.get(field)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| invalid(field))
    };
    if number("schemaVersion")? != 1 {
        return Err(AffinityError::InvalidRecord(
            "unsupported schemaVersion".into(),
        ));
    }
    // PoolId is opaque and already supports serde; do not parse its derivation.
    let pool = serde_json::from_value(Value::String(string("poolId")?.into()))
        .map_err(|_| invalid("poolId"))?;
    let updated_at = number("updatedAt")?;
    let expires_at = number("expiresAt")?;
    if expires_at <= updated_at {
        return Err(invalid("expiresAt"));
    }
    Ok(AffinityBinding {
        pool,
        revision: string("revision")?.into(),
        updated_at,
        expires_at,
    })
}

/// The revision a stored item carries, if it has one, without validating the
/// rest: a conditional replace only needs to know whose write is in place.
pub(crate) fn revision(item: &Value) -> Option<&str> {
    item.get("revision").and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_global_common::{PoolIdDeriver, PoolKey, V1PoolIdDeriver};

    fn example() -> AffinityKey {
        AffinityKey {
            scope: "production".into(),
            tenant: "anonymous".into(),
            policy: "headroom-v1".into(),
            model: "qwen".into(),
            session: "session-1".into(),
        }
    }

    fn binding() -> AffinityBinding {
        AffinityBinding {
            pool: V1PoolIdDeriver.derive(&PoolKey::new("ohio", "dynamo", "blue").unwrap()),
            revision: "r1".into(),
            updated_at: 100,
            expires_at: 400,
        }
    }

    #[test]
    fn ids_are_unambiguous_scoped_and_valid_cosmos_ids() {
        let original = example();
        let base = id(&original);
        assert!(base.len() < 255);
        assert!(!base.contains(['/', '\\', '?', '#']));
        // Moving a character between adjacent fields changes the id.
        let mut shifted = original.clone();
        shifted.tenant = "anonymou".into();
        shifted.session = "ssession-1".into();
        assert_ne!(id(&shifted), base);
        let changes: [fn(&mut AffinityKey); 5] = [
            |key| key.scope = "staging".into(),
            |key| key.tenant = "other".into(),
            |key| key.policy = "headroom-v2".into(),
            |key| key.model = "llama".into(),
            |key| key.session = "session-2".into(),
        ];
        for change in changes {
            let mut changed = original.clone();
            change(&mut changed);
            assert_ne!(id(&changed), base);
        }
    }

    #[test]
    fn a_binding_round_trips_and_outlives_its_expiry_in_storage() {
        let item = encode(&example(), &binding());
        assert_eq!(decode(&item).unwrap(), binding());
        assert_eq!(item["id"], id(&example()));
        assert_eq!(item["ttl"], 300 + CLEANUP_AFTER_EXPIRY_SECS);
        assert_eq!(revision(&item), Some("r1"));
    }

    #[test]
    fn undecodable_items_are_invalid_records() {
        let item = encode(&example(), &binding());
        for (field, value) in [
            ("schemaVersion", json!(2)),
            ("poolId", json!("")),
            ("revision", json!(null)),
            ("updatedAt", json!("100")),
            ("expiresAt", json!(100)),
        ] {
            let mut broken = item.clone();
            broken[field] = value;
            assert!(
                matches!(decode(&broken), Err(AffinityError::InvalidRecord(_))),
                "{field}"
            );
        }
    }
}
