// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The policy files load through Dynamo's own policy loader, which denies unknown keys.

use dynamo_kv_router::scheduling::policy_config::RouterPolicyConfig;

const M1_POLICY: &str = include_str!("data/unit-policy.yaml");

#[test]
fn dynamos_loader_accepts_the_m1_policy_file() {
    let config = RouterPolicyConfig::from_yaml(M1_POLICY).expect("the policy loads");
    let classifier = config.request_classifier().expect("classifier configured");
    assert_eq!(classifier.classifier_type(), "session-scheduler");
    // Decode placement is the router's default: the file names no worker selection.
    assert!(config.worker_selection().is_none());
}

#[test]
fn dynamos_loader_rejects_plugin_keys_at_the_top_level() {
    let misplaced = M1_POLICY.replace(
        "request_classifier:\n",
        "admission: {}\nrequest_classifier:\n",
    );
    assert!(RouterPolicyConfig::from_yaml(&misplaced).is_err());
}
