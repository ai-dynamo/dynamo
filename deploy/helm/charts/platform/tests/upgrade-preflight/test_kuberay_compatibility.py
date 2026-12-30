# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
# The external preflight enforces the minimum annotation, not the bundled chart version.
MINIMUM = (
    re.search(
        r"(?m)^  dynamo\.nvidia\.com/kuberay-min-version: (\S+)",
        (ROOT / "Chart.yaml").read_text(),
    )
    .group(1)
    .strip("\"'")
)
SCRIPT = ROOT / "files/upgrade-preflight/checks/kuberay-compatibility/check.py"
SPEC = importlib.util.spec_from_file_location("preflight", SCRIPT)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)

DEPLOYMENTS = "/apis/apps/v1/deployments"
CRD_PATH = "/apis/apiextensions.k8s.io/v1/customresourcedefinitions/"
CRD_SOURCE = "github.com/ray-project/kuberay/ray-operator/config/crd"


class KubeRayPreflightTest(unittest.TestCase):
    def setUp(self):
        self.major, minor, patch, *_ = preflight.version(MINIMUM)
        self.stable = f"v{self.major}.{minor}.{patch}"
        self.container = {
            "name": "kuberay-operator",
            "image": "quay.io/kuberay/operator:v" + MINIMUM.lstrip("v"),
        }
        self.controller = {
            "metadata": {"generation": 1},
            "spec": {"template": {"spec": {"containers": [self.container]}}},
            "status": dict(
                observedGeneration=1, replicas=1, updatedReplicas=1, availableReplicas=1
            ),
        }
        self.crd = {"spec": {"versions": [{"name": "v1", "served": True}]}}
        self.get = Mock(side_effect=self.respond)

    def respond(self, path, missing_ok=False):
        if path.startswith(CRD_PATH):
            return self.crd
        if path == DEPLOYMENTS:
            return {"items": [self.controller]}
        return self.controller

    def test_orders_release_versions_numerically(self):
        for earlier, later in (
            ("v1.7.0", "v1.7.1"),
            ("1.7.1", "v1.10.0"),
            ("v1.10.9", "2.0.0"),
        ):
            with self.subTest(earlier=earlier, later=later):
                self.assertLess(preflight.version(earlier), preflight.version(later))
        self.assertEqual(preflight.version("1.7.1"), preflight.version("v1.7.1"))

    def test_uses_the_supplied_minimum(self):
        higher = f"v{self.major + 1}.0.0"
        with self.assertRaisesRegex(ValueError, re.escape(higher) + " or later"):
            preflight.check(self.get, higher)

    def test_accepts_release_and_rejects_old_or_unverifiable_images(self):
        for tag in (
            self.stable,
            self.stable.lstrip("v"),
            self.stable + "@sha256:abc",
            f"v{self.major + 1}.0.0",
        ):
            with self.subTest(tag=tag):
                self.container["image"] = "registry:5000/kuberay/operator:" + tag
                preflight.check(self.get, MINIMUM)
        with self.assertRaisesRegex(ValueError, "or later"):
            self.container["image"] = "quay.io/kuberay/operator:v0.6.0"
            preflight.check(self.get, MINIMUM)
        for image in (
            "quay.io/kuberay/operator:nightly",
            "quay.io/kuberay/operator:fb5edf56",
            "quay.io/kuberay/operator:latest",
            "quay.io/kuberay/operator:" + self.stable + "-odh",
            "quay.io/kuberay/operator:" + self.stable + "-rc.0",
            f"quay.io/kuberay/operator:v{self.major + 1}.0.0-rc.0",
            "quay.io/kuberay/operator@sha256:abc",
            "registry:5000/kuberay/operator",
        ):
            # Release-candidate and other unverifiable tags name the escape hatch.
            with (
                self.subTest(image=image),
                self.assertRaisesRegex(ValueError, "release-tagged image"),
            ):
                self.container["image"] = image
                preflight.check(self.get, MINIMUM)

    def test_blocks_missing_or_ambiguous_controllers_and_incomplete_rollouts(self):
        # Selecting a Deployment cannot fix a missing controller, so absence asks for KubeRay.
        renamed = {
            "metadata": {"generation": 1},
            "spec": {"template": {"spec": {"containers": [{"name": "manager"}]}}},
        }
        install = f"Install KubeRay {re.escape(MINIMUM)} or later"
        select = "upgradePreflight.checks.kuberayCompatibility.namespace and upgradePreflight.checks.kuberayCompatibility.deploymentName"
        for controllers, message in (
            ([], install),
            ([renamed], install),
            ([self.controller, self.controller], select),
        ):
            with (
                self.subTest(count=len(controllers)),
                self.assertRaisesRegex(ValueError, message),
            ):
                preflight.check(lambda path, **_: {"items": controllers}, MINIMUM)
        for field in ("observedGeneration", "updatedReplicas", "availableReplicas"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "rollout"),
            ):
                self.controller["status"][field] = 0
                preflight.check(self.get, MINIMUM)
            self.controller["status"][field] = 1

    def test_blocks_missing_or_unserved_crds_before_waiting_for_the_rollout(self):
        # A controller without its CRDs never becomes available, so report the CRDs first.
        self.controller["status"]["availableReplicas"] = 0
        # The fix names the CRD source for the running controller, with a v-prefixed ref.
        self.container["image"] = "quay.io/kuberay/operator:" + self.stable.lstrip("v")
        source = f'"{CRD_SOURCE}?ref={self.stable}"'
        # kubectl create cannot update an existing CRD, so stale CRDs need kubectl replace.
        for crd, command in (
            (None, "kubectl create -k " + source),
            (
                {"spec": {"versions": [{"name": "v1", "served": False}]}},
                "kubectl replace -k " + source,
            ),
            (
                {"spec": {"versions": [{"name": "v1alpha1", "served": True}]}},
                "kubectl replace -k " + source,
            ),
        ):
            with (
                self.subTest(crd=crd),
                self.assertRaisesRegex(ValueError, re.escape(command)),
            ):
                self.crd = crd
                preflight.check(self.get, MINIMUM)

    def test_reads_only_deployments_and_named_crds_and_blocks_api_errors(self):
        preflight.check(self.get, MINIMUM)
        self.assertEqual(
            [call.args[0] for call in self.get.call_args_list],
            [
                DEPLOYMENTS,
                CRD_PATH + "rayclusters.ray.io",
                CRD_PATH + "rayjobs.ray.io",
            ],
        )
        self.get.side_effect = PermissionError("HTTP 403")
        with self.assertRaises(PermissionError):
            preflight.check(self.get, MINIMUM)

    def test_ignores_the_bundled_kuberay_of_this_release(self):
        # The upgrade that turns off global.kuberay.install runs this hook before it deletes
        # the bundled controller, so that controller cannot satisfy the external check.
        self.controller["metadata"].update(
            namespace="dynamo-system",
            labels={"app.kubernetes.io/instance": "dynamo-platform"},
            annotations={
                "meta.helm.sh/release-name": "dynamo-platform",
                "meta.helm.sh/release-namespace": "dynamo-system",
            },
        )
        for selection in (("", ""), ("dynamo-system", "kuberay-operator")):
            with (
                self.subTest(selection=selection),
                self.assertRaisesRegex(ValueError, "outside this Helm release"),
            ):
                preflight.check(
                    self.get, MINIMUM, *selection, "dynamo-system", "dynamo-platform"
                )
        # Another release, or the same release name in another namespace, is external.
        for release in (("dynamo-system", "other"), ("other", "dynamo-platform")):
            with self.subTest(release=release):
                preflight.check(self.get, MINIMUM, "", "", *release)

    def test_unannotated_release_labels_are_not_accepted_as_external(self):
        self.controller["metadata"].update(
            namespace="dynamo-system",
            labels={"app.kubernetes.io/instance": "dynamo-platform"},
        )
        with self.assertRaisesRegex(ValueError, "outside this Helm release"):
            preflight.check(
                self.get, MINIMUM, "", "", "dynamo-system", "dynamo-platform"
            )

    @unittest.skipUnless(shutil.which("helm"), "requires Helm CLI")
    def test_render_time_and_job_policies_agree(self):
        cases = []
        for image, expected in (
            ("quay.io/kuberay/operator:v1.7.0", True),
            ("quay.io/kuberay/operator:v1.10.0", True),
            ("registry:5000/kuberay/operator:v1.7.1@sha256:abc", True),
            ("quay.io/kuberay/operator@sha256:abc", False),
            ("quay.io/kuberay/operator:v0.6.0", False),
        ):
            controller = copy.deepcopy(self.controller)
            controller["metadata"]["namespace"] = "external-system"
            controller["spec"]["template"]["spec"]["containers"][0]["image"] = image
            cases.append((image, controller, {}, expected))
        for field, value in (
            ("observedGeneration", 0),
            ("updatedReplicas", 0),
            ("availableReplicas", 0),
        ):
            controller = copy.deepcopy(self.controller)
            controller["status"][field] = value
            cases.append((field, controller, {}, False))
        cases.append(
            (
                "missing RayJob API",
                copy.deepcopy(self.controller),
                {"rayjobs.ray.io": None},
                False,
            )
        )
        cases.append(
            (
                "unserved v1",
                copy.deepcopy(self.controller),
                {
                    "rayjobs.ray.io": {
                        "spec": {"versions": [{"name": "v1", "served": False}]}
                    }
                },
                False,
            )
        )
        owned = copy.deepcopy(self.controller)
        owned["metadata"].update(
            namespace="test-system",
            annotations={
                "meta.helm.sh/release-name": "proto",
                "meta.helm.sh/release-namespace": "test-system",
            },
        )
        cases.append(("owned bundle", owned, {}, False))
        lookalike = copy.deepcopy(self.controller)
        lookalike["metadata"].update(
            namespace="test-system", labels={"app.kubernetes.io/instance": "proto"}
        )
        cases.append(("labels without ownership", lookalike, {}, False))

        with tempfile.TemporaryDirectory() as directory:
            chart = Path(directory)
            (chart / "templates").mkdir()
            (chart / "Chart.yaml").write_text(
                "apiVersion: v2\nname: parity\nversion: 0.0.0\n"
            )
            shutil.copy(ROOT / "templates/_kuberay-validation.tpl", chart / "templates")
            (chart / "templates/check.yaml").write_text(
                '{{- include "dynamo-platform.kuberay.validateExternal" '
                '(dict "root" . "deployments" .Values.deployments '
                '"minimum" .Values.minimum "crds" .Values.crds) }}\n'
                "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: parity\n"
            )
            for name, controller, overrides, expected in cases:
                with self.subTest(name=name):
                    crds = {key: copy.deepcopy(self.crd) for key in preflight.CRDS}
                    crds.update(overrides)

                    def get(path, missing_ok=False):
                        if path.startswith(CRD_PATH):
                            return crds[path.removeprefix(CRD_PATH)]
                        return {"items": [controller]}

                    if expected:
                        preflight.check(get, MINIMUM, "", "", "test-system", "proto")
                    else:
                        with self.assertRaises(ValueError):
                            preflight.check(
                                get, MINIMUM, "", "", "test-system", "proto"
                            )
                    values = chart / "values.json"
                    values.write_text(
                        json.dumps(
                            {
                                "minimum": MINIMUM,
                                "deployments": [controller],
                                "crds": crds,
                            }
                        )
                    )
                    result = subprocess.run(
                        [
                            "helm",
                            "template",
                            "proto",
                            str(chart),
                            "--namespace",
                            "test-system",
                            "--values",
                            str(values),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode == 0, expected, result.stdout + result.stderr
                    )

    def test_explicit_controller_reference(self):
        preflight.check(self.get, MINIMUM, "kuberay", "kuberay-operator")
        self.assertEqual(
            self.get.call_args_list[0].args,
            ("/apis/apps/v1/namespaces/kuberay/deployments/kuberay-operator",),
        )
