# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep API-server reuse separate from transport and select the owned Kind context explicitly."""

import copy
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import capture_compatibility as capture
import yaml


def kind_configuration():
    return {
        "apiVersion": "v1",
        "kind": "Config",
        "current-context": "kind-owned",
        "clusters": [
            {
                "name": "kind-owned",
                "cluster": {
                    "server": "https://kind.invalid:6443",
                    "certificate-authority-data": "kind-ca",
                },
            }
        ],
        "contexts": [
            {
                "name": "kind-owned",
                "context": {"cluster": "kind-owned", "user": "kind-owned"},
            }
        ],
        "users": [
            {
                "name": "kind-owned",
                "user": {
                    "client-certificate-data": "kind-cert",
                    "client-key-data": "kind-key",
                },
            }
        ],
    }


class CaptureTransportTest(unittest.TestCase):
    def test_api_reuse_inherits_the_initial_kind_transport_mode(self):
        rendered, _ = capture.render_harness(
            capture.SCENARIOS["missing-origin"], "1.5.0"
        )
        self.assertIn(
            'if os.Getenv("UPGRADE_CAPTURE_KIND_TRANSPORT") == "true" { captureKindWebhooks(t, env) }',
            rendered,
        )
        child = next(
            line for line in rendered.splitlines() if "cmd.Env = append" in line
        )
        self.assertIn("os.Environ()", child)
        self.assertIn('"USE_EXISTING_CLUSTER=true"', child)
        self.assertNotIn("UPGRADE_CAPTURE_KIND_TRANSPORT", child)

        for kind in (False, True):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                destination = root / "capture"
                dgd = {
                    "kind": "DynamoGraphDeployment",
                    "metadata": {
                        "uid": "dgd",
                        "annotations": {
                            capture.ORIGIN_ANNOTATION: "1.5.0",
                            capture.WORKER_HASH_ANNOTATION: "hash",
                            "nvidia.com/enable-grove": "true",
                        },
                    },
                    "spec": {},
                }
                objects = [
                    dgd,
                    {
                        "kind": "PodCliqueSet",
                        "metadata": {"uid": "pcs", "name": "workers", "generation": 1},
                        "spec": {},
                    },
                ]
                scenario = capture.Scenario(
                    name="mode-test",
                    releases={"1.5.0": "a" * 40, "1.6.0": "b" * 40},
                    creation="test",
                    scope="transport",
                    create=lambda: dgd,
                    origin="1.5.0",
                )
                calls = []

                def run(arguments, **kwargs):
                    calls.append(kwargs["env"])
                    for version in scenario.releases:
                        (destination / f"{version}.json").write_text(
                            json.dumps(objects)
                        )

                def export(source, output):
                    output.write_text(yaml.safe_dump_all(objects))

                with mock.patch.dict(
                    os.environ, {"UPGRADE_CAPTURE_KIND_TRANSPORT": "true"}
                ), mock.patch.object(
                    capture,
                    "private_kind_kubeconfig",
                    return_value=root / "private.kubeconfig",
                ) as private, mock.patch.object(
                    capture, "prepare_release_tree", return_value=root
                ), mock.patch.object(
                    capture.subprocess, "run", side_effect=run
                ), mock.patch.object(
                    capture, "export_snapshot", side_effect=export
                ):
                    capture.capture(scenario, destination, kind)
                self.assertEqual(private.call_count, int(kind))
                first = calls[0]
                self.assertEqual(str(kind).lower(), first["USE_EXISTING_CLUSTER"])
                self.assertEqual(
                    str(kind).lower(), first["UPGRADE_CAPTURE_KIND_TRANSPORT"]
                )
                nested = dict(first, USE_EXISTING_CLUSTER="true")
                self.assertEqual(
                    str(kind).lower(), nested["UPGRADE_CAPTURE_KIND_TRANSPORT"]
                )
                provenance = json.loads((destination / "provenance.json").read_text())
                self.assertEqual(
                    "kind" if kind else "envtest", provenance["captureMode"]
                )
                if kind:
                    self.assertEqual(
                        str(root / "private.kubeconfig"), first["KUBECONFIG"]
                    )

    def test_kind_context_is_selected_without_editing_the_user_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected = kind_configuration()
            user = copy.deepcopy(selected)
            user["current-context"] = "production"
            user["contexts"].append(
                {
                    "name": "production",
                    "context": {"cluster": "production", "user": "production"},
                }
            )
            user["clusters"].append(
                {
                    "name": "production",
                    "cluster": {"server": "https://production.invalid:6443"},
                }
            )
            user["users"].append(
                {"name": "production", "user": {"token": "unrelated-token"}}
            )
            original = root / "user.kubeconfig"
            original.write_text(yaml.safe_dump(user))
            before = original.read_bytes()
            responses = [
                json.dumps(
                    {
                        "io.x-k8s.kind.cluster": "owned",
                        "io.x-k8s.kind.role": "control-plane",
                    }
                ),
                json.dumps(selected),
                yaml.safe_dump(selected),
            ]
            with mock.patch.dict(
                os.environ,
                {
                    "DYNAMO_CLUSTERTEST_CONTEXT": "kind-owned",
                    "KUBECONFIG": str(original),
                    "KUBECTL": "kubectl-test",
                    "KIND_BIN": "kind-test",
                },
            ), mock.patch.object(
                capture.subprocess, "check_output", side_effect=responses
            ) as commands:
                path = capture.private_kind_kubeconfig(root)
            self.assertEqual(before, original.read_bytes())
            self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
            self.assertEqual(selected, yaml.safe_load(path.read_text()))
            self.assertEqual(
                [
                    "kubectl-test",
                    "--context",
                    "kind-owned",
                    "config",
                    "view",
                    "--minify",
                    "--raw",
                    "--flatten",
                    "-o",
                    "json",
                ],
                commands.call_args_list[1].args[0],
            )
            self.assertNotIn("production", path.read_text())

    def test_mismatched_named_context_is_rejected_before_release_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected = kind_configuration()
            selected["clusters"][0]["cluster"][
                "server"
            ] = "https://production.invalid:6443"
            responses = [
                json.dumps(
                    {
                        "io.x-k8s.kind.cluster": "owned",
                        "io.x-k8s.kind.role": "control-plane",
                    }
                ),
                json.dumps(selected),
                yaml.safe_dump(kind_configuration()),
            ]
            with mock.patch.dict(
                os.environ, {"DYNAMO_CLUSTERTEST_CONTEXT": "kind-owned"}
            ), mock.patch.object(
                capture.subprocess, "check_output", side_effect=responses
            ), mock.patch.object(
                capture, "prepare_release_tree"
            ) as prepare, mock.patch.object(
                capture.subprocess, "run"
            ) as run:
                with self.assertRaisesRegex(
                    ValueError, "differs from the disposable Kind cluster"
                ):
                    capture.capture(
                        capture.SCENARIOS["missing-origin"], root / "capture", True
                    )
            prepare.assert_not_called()
            run.assert_not_called()

    def test_non_kind_context_and_unowned_node_are_rejected(self):
        for context, labels in (
            ("production", {}),
            (
                "kind-owned",
                {
                    "io.x-k8s.kind.cluster": "another",
                    "io.x-k8s.kind.role": "control-plane",
                },
            ),
        ):
            with self.subTest(
                context=context
            ), tempfile.TemporaryDirectory() as temporary, mock.patch.dict(
                os.environ, {"DYNAMO_CLUSTERTEST_CONTEXT": context}
            ), mock.patch.object(
                capture.subprocess, "check_output", return_value=json.dumps(labels)
            ) as commands:
                with self.assertRaises(ValueError):
                    capture.private_kind_kubeconfig(Path(temporary))
                self.assertEqual(int(context.startswith("kind-")), commands.call_count)

    def test_capture_requires_the_expected_immediate_workloads(self):
        dgd = {
            "kind": "DynamoGraphDeployment",
            "metadata": {
                "uid": "dgd",
                "annotations": {
                    capture.WORKER_HASH_ANNOTATION: "hash",
                    "nvidia.com/enable-grove": "true",
                },
            },
            "spec": {"components": [{"multinode": {"nodeCount": 2}}]},
        }
        with self.assertRaisesRegex(ValueError, "no immediate workloads"):
            capture.takeover_safety([dgd])
        workload = {
            "kind": "Deployment",
            "metadata": {"uid": "workload", "name": "workers", "generation": 1},
            "spec": {},
        }
        with self.assertRaisesRegex(ValueError, "expected PodCliqueSet"):
            capture.takeover_safety([dgd, workload])
        dgd["metadata"]["annotations"]["nvidia.com/enable-grove"] = "false"
        with self.assertRaisesRegex(ValueError, "expected LeaderWorkerSet"):
            capture.takeover_safety([dgd, workload])
        workload["kind"] = "LeaderWorkerSet"
        self.assertEqual(
            "LeaderWorkerSet",
            capture.takeover_safety([dgd, workload])["workloads"][0]["kind"],
        )


if __name__ == "__main__":
    unittest.main()
