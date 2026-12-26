# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve literal allocator addresses without masking Service intent or capture provenance."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import generate_upgrade_fixtures as fixtures
import normalize_upgrade_service_ips as normalize
import test_upgrade_versions as lifecycle
import yaml


def service():
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": "worker",
            "namespace": "history",
            "annotations": {"hash": "09458883"},
        },
        "spec": {
            "type": "ClusterIP",
            "clusterIP": "10.0.0.1",
            "clusterIPs": ["10.0.0.1"],
            "ipFamilies": ["IPv4"],
            "ipFamilyPolicy": "SingleStack",
            "selector": {"app": "worker"},
            "ports": [{"port": 8000, "targetPort": 8000}],
        },
    }


class ServiceIPPreservationTest(unittest.TestCase):
    def setUp(self):
        self.before = service()
        self.captured = copy.deepcopy(self.before)
        self.captured["spec"].update(clusterIP="10.96.0.7", clusterIPs=["10.96.0.7"])

    def test_only_ip_scalar_bytes_change(self):
        old = "# recorded export\n" + yaml.safe_dump(self.before, sort_keys=False)
        old = old.replace("clusterIP: 10.0.0.1", 'clusterIP: "10.0.0.1"').replace(
            "- 10.0.0.1", "- '10.0.0.1'"
        )
        for ending in ("\n", "\r\n"):
            with self.subTest(ending=repr(ending)):
                predecessor = old.replace("\n", ending)
                captured = predecessor.replace("10.0.0.1", "10.96.0.7")
                published, count = fixtures.preserve_service_ips(captured, predecessor)
                self.assertEqual(predecessor, published)
                self.assertEqual(1, count)
                self.assertIn("09458883", published)

    def test_dual_stack_values_remain_literal(self):
        for obj, ipv4, ipv6 in (
            (self.before, "10.0.0.1", "fd00::1"),
            (self.captured, "10.96.0.7", "fd01::7"),
        ):
            obj["spec"].update(
                clusterIP=ipv4,
                clusterIPs=[ipv4, ipv6],
                ipFamilies=["IPv4", "IPv6"],
                ipFamilyPolicy="RequireDualStack",
            )
        old, raw = yaml.safe_dump(self.before), yaml.safe_dump(self.captured)
        self.assertEqual((old, 1), fixtures.preserve_service_ips(raw, old))

    def test_changed_intent_missing_pairs_and_identity_are_not_hidden(self):
        changes = {
            "headless": lambda o: o["spec"].update(
                clusterIP="None", clusterIPs=["None"]
            ),
            "selector": lambda o: o["spec"].update(selector={"app": "different"}),
            "ports": lambda o: o["spec"].update(
                ports=[{"port": 8001, "targetPort": 8000}]
            ),
            "type": lambda o: o["spec"].update(type="NodePort"),
            "family": lambda o: o["spec"].update(
                clusterIP="fd01::7", clusterIPs=["fd01::7"], ipFamilies=["IPv6"]
            ),
            "family-policy": lambda o: o["spec"].update(
                ipFamilyPolicy="PreferDualStack"
            ),
            "missing-clusterIP": lambda o: o["spec"].pop("clusterIP"),
            "missing-clusterIPs": lambda o: o["spec"].pop("clusterIPs"),
            "inconsistent-pair": lambda o: o["spec"].update(clusterIPs=["10.96.0.8"]),
            "name": lambda o: o["metadata"].update(name="different"),
            "namespace": lambda o: o["metadata"].update(namespace="different"),
            "api-version": lambda o: o.update(apiVersion="other/v1"),
            "kind": lambda o: o.update(kind="OtherService"),
        }
        for name, change in changes.items():
            with self.subTest(case=name):
                captured = copy.deepcopy(self.captured)
                change(captured)
                text = yaml.safe_dump(captured)
                self.assertEqual(
                    (text, 0),
                    fixtures.preserve_service_ips(text, yaml.safe_dump(self.before)),
                )
        for missing in ("clusterIP", "clusterIPs"):
            with self.subTest(missing_predecessor=missing):
                old = copy.deepcopy(self.before)
                old["spec"].pop(missing)
                raw = yaml.safe_dump(self.captured)
                self.assertEqual(
                    (raw, 0), fixtures.preserve_service_ips(raw, yaml.safe_dump(old))
                )
        raw = yaml.safe_dump(self.captured)
        self.assertEqual((raw, 0), fixtures.preserve_service_ips(raw, ""))

    def test_other_documents_and_fields_stay_visible(self):
        old = yaml.safe_dump(self.before)
        other = "---\napiVersion: nvidia.com/v1beta1\nkind: DynamoGraphDeployment\nmetadata: {name: worker, namespace: history}\nspec: {revision: changed}\n"
        raw = yaml.safe_dump(self.captured) + other
        published, count = fixtures.preserve_service_ips(raw, old)
        self.assertEqual(old + other, published)
        self.assertEqual(1, count)


class ServiceIPPublicationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tree = self.root / "fixtures"
        for name, value in (("ROOT", self.root), ("FIXTURES", self.tree)):
            context = patch.object(fixtures, name, value)
            context.start()
            self.addCleanup(context.stop)
        self.old = yaml.safe_dump(service(), sort_keys=False)
        self.raw = self.old.replace("10.0.0.1", "10.96.0.7")
        self.initial_locks = {}
        for role in ("history", "compatibility"):
            path = self.tree / role / "case/input.yaml"
            path.parent.mkdir(parents=True)
            path.write_text(self.raw)
            path.with_name("output.yaml").write_text("golden stays unchanged\n")
            lock = {
                "sourceKind": "release-tag",
                "sourceRef": "v1.7.0",
                "sourceRevision": "7" * 40,
                "reconciledVersion": "1.7.0",
                "inputs": {f"{role}/case/input.yaml": fixtures.digest(path)},
            }
            self.initial_locks[role] = copy.deepcopy(lock)
            (self.tree / f"{role}.lock.json").write_text(json.dumps(lock))
        (self.tree / "RECONCILED_VERSION").write_text("1.7.0\n")
        (self.tree / "capture-v1.6.0.json").write_text("frozen inventory\n")
        self.rev = patch.object(normalize, "revision", return_value="a" * 40)
        self.rev.start()
        self.addCleanup(self.rev.stop)
        self.git = patch.object(normalize, "git_input", return_value=self.old)
        self.git.start()
        self.addCleanup(self.git.stop)

    def test_dry_run_atomic_publication_and_idempotent_provenance(self):
        before = {
            p.relative_to(self.tree): p.read_bytes()
            for p in self.tree.rglob("*")
            if p.is_file()
        }
        planned = normalize.normalize_exports("v1.7.0", "equivalent")
        self.assertEqual(2, len(planned["changedInputs"]))
        self.assertEqual(
            before,
            {
                p.relative_to(self.tree): p.read_bytes()
                for p in self.tree.rglob("*")
                if p.is_file()
            },
        )
        result = normalize.normalize_exports(
            "v1.7.0", "equivalent", apply=True, audit_dir=self.root / "audit"
        )
        self.assertEqual(2, result["baselineIdenticalInputs"])
        for role in ("history", "compatibility"):
            lock = json.loads((self.tree / f"{role}.lock.json").read_text())
            for key, value in self.initial_locks[role].items():
                if key != "inputs":
                    self.assertEqual(value, lock[key])
            relative = f"{role}/case/input.yaml"
            self.assertEqual(self.old, (self.tree / relative).read_text())
            self.assertEqual(self.raw, (self.root / "audit" / relative).read_text())
            record = lock["exportNormalization"]["inputs"][relative]
            self.assertEqual(
                hashlib.sha256(self.raw.encode()).hexdigest(),
                record["capturedInputSHA256"],
            )
            self.assertEqual(
                hashlib.sha256(self.old.encode()).hexdigest(),
                record["baselineInputSHA256"],
            )
            self.assertEqual(
                record["baselineInputSHA256"], record["publishedInputSHA256"]
            )
            fixtures.check_export_normalization(lock, self.tree)
            self.assertEqual(
                "golden stays unchanged\n",
                (self.tree / role / "case/output.yaml").read_text(),
            )
        self.assertEqual(
            [], normalize.normalize_exports("v1.7.0", apply=True)["changedInputs"]
        )
        self.assertEqual("1.7.0\n", (self.tree / "RECONCILED_VERSION").read_text())
        self.assertEqual(
            "frozen inventory\n", (self.tree / "capture-v1.6.0.json").read_text()
        )

    def test_missing_counterpart_is_unchanged(self):
        self.git.stop()
        with patch.object(normalize, "git_input", return_value=None):
            self.assertEqual(
                [], normalize.normalize_exports("v1.7.0", apply=True)["changedInputs"]
            )

    def test_unchanged_role_keeps_its_original_export_provenance(self):
        normalize.normalize_exports("v1.7.0", apply=True)
        preserved = (self.tree / "history.lock.json").read_bytes()
        (self.tree / "compatibility/case/input.yaml").write_text(self.raw)
        (self.tree / "compatibility.lock.json").write_text(
            json.dumps(self.initial_locks["compatibility"])
        )
        with patch.object(normalize, "revision", return_value="b" * 40):
            normalize.normalize_exports("another-pinned-ref", apply=True)
        self.assertEqual(preserved, (self.tree / "history.lock.json").read_bytes())

    def test_failed_publication_restores_original_tree(self):
        before = {
            p.relative_to(self.tree): p.read_bytes()
            for p in self.tree.rglob("*")
            if p.is_file()
        }
        rename = Path.rename

        def fail_stage(path, target):
            if path.name.startswith(".upgrade-service-ips-"):
                raise OSError("publication interrupted")
            return rename(path, target)

        with patch.object(Path, "rename", fail_stage), self.assertRaisesRegex(
            OSError, "interrupted"
        ):
            normalize.normalize_exports("v1.7.0", apply=True)
        self.assertEqual(
            before,
            {
                p.relative_to(self.tree): p.read_bytes()
                for p in self.tree.rglob("*")
                if p.is_file()
            },
        )

    def test_non_equivalent_baseline_is_rejected_without_writes(self):
        with patch.object(
            normalize, "revision", side_effect=["a" * 40, "b" * 40]
        ), patch.object(
            normalize,
            "git_input",
            side_effect=lambda commit, path: self.old
            if commit == "a" * 40
            else self.old + "# different\n",
        ), self.assertRaisesRegex(
            ValueError, "Baseline refs differ"
        ):
            normalize.normalize_exports("baseline", "not-equivalent", apply=True)
        self.assertEqual(self.raw, (self.tree / "history/case/input.yaml").read_text())

    def test_inventory_and_provenance_tampering_are_rejected(self):
        path = self.tree / "history/case/input.yaml"
        path.write_text(self.raw + "# unrecorded change\n")
        with self.assertRaisesRegex(ValueError, "inventory"):
            normalize.normalize_exports("v1.7.0", apply=True)
        path.write_text(self.raw)
        normalize.normalize_exports("v1.7.0", apply=True)
        lock = json.loads((self.tree / "history.lock.json").read_text())
        lock["exportNormalization"]["inputs"]["history/case/input.yaml"][
            "publishedInputSHA256"
        ] = ("0" * 64)
        with self.assertRaisesRegex(ValueError, "provenance"):
            fixtures.check_export_normalization(lock, self.tree)


class ServiceIPRegenerationTest(unittest.TestCase):
    def test_future_capture_preserves_predecessor_literals_at_publication(self):
        harness = lifecycle.UpgradeFixtureLifecycleTest("runTest")
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        inventory = fixtures.require_complete_matrix("v1.6.0")
        original = {
            p.relative_to(fixtures.FIXTURES).as_posix(): p.read_bytes()
            for p in fixtures.fixture_inputs("history")
        }
        raw_exports = {}

        def capture(command, *, env, **kwargs):
            harness.capture_api_outputs(command, env=env, **kwargs)
            root = Path(env["DYNAMO_UPGRADE_CAPTURE_DIR"])
            for relative in original:
                path = root / relative
                objects = list(yaml.safe_load_all(path.read_text()))
                for obj in objects:
                    if (
                        obj["kind"] == "Service"
                        and obj["spec"].get("clusterIP") != "None"
                    ):
                        obj["spec"].update(
                            clusterIP="10.96.7.8", clusterIPs=["10.96.7.8"]
                        )
                path.write_text(yaml.safe_dump_all(objects))
                raw_exports[relative] = path.read_bytes()

        def show(command, **kwargs):
            relative = command[-1].split(":", 1)[1]
            return (fixtures.ROOT / relative).read_bytes()

        with patch.object(
            fixtures,
            "capture_source",
            return_value={
                "sourceKind": "release-tag",
                "sourceRef": "v1.6.0",
                "sourceRevision": inventory["sourceRevision"],
            },
        ), patch.object(fixtures.subprocess, "run", side_effect=capture), patch.object(
            fixtures.subprocess, "check_output", side_effect=show
        ):
            fixtures.regenerate(release_tag="v1.6.0")
        lock = json.loads((fixtures.FIXTURES / "history.lock.json").read_text())
        for relative, old in original.items():
            published = (fixtures.FIXTURES / relative).read_bytes()
            expected, count = fixtures.preserve_service_ips(
                raw_exports[relative].decode(), old.decode()
            )
            self.assertGreater(count, 0)
            self.assertEqual(expected.encode(), published)
            self.assertIn(b"reconciled by 1.6.0", published)
            self.assertEqual(
                hashlib.sha256(raw_exports[relative]).hexdigest(),
                lock["exportNormalization"]["inputs"][relative]["capturedInputSHA256"],
            )
        fixtures.check()
