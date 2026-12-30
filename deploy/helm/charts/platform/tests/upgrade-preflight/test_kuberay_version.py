# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "files/upgrade-preflight/checks/kuberay-compatibility/check.py"
# The installation guide repeats the README's command for creating the bundled CRDs.
INSTALL_GUIDE = (
    ROOT.parents[3] / "docs/fern/pages/kubernetes/installation/install-dynamo.md"
)
SPEC = importlib.util.spec_from_file_location("preflight", SCRIPT)
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


def annotation(name):
    """Return a plain-scalar annotation from the production Chart.yaml."""
    return (
        re.search(
            rf"(?m)^  dynamo\.nvidia\.com/{re.escape(name)}: (?:&\w+ )?(\S+)$",
            (ROOT / "Chart.yaml").read_text(),
        )
        .group(1)
        .strip("\"'")
    )


class KubeRayVersionAnnotationTest(unittest.TestCase):
    def test_minimum_does_not_exceed_bundled_version(self):
        # Compare with the preflight's own ordering so the bundled KubeRay always passes it.
        minimum = annotation("kuberay-min-version")
        bundled = annotation("kuberay-version")
        self.assertLessEqual(
            preflight.version(minimum),
            preflight.version(bundled),
            f"kuberay-min-version {minimum} exceeds bundled kuberay-version {bundled}",
        )

    def test_crd_commands_use_the_bundled_version(self):
        # The README and the installation guide tell users to create the bundled CRDs
        # before enabling install on upgrade.
        for document in (ROOT / "README.md.gotmpl", INSTALL_GUIDE):
            with self.subTest(document=document.name):
                refs = re.findall(
                    r"ray-operator/config/crd\?ref=v(\d[^\"\s]*)", document.read_text()
                )
                self.assertEqual(set(refs), {annotation("kuberay-version")})


@unittest.skipUnless(shutil.which("helm"), "requires Helm CLI")
class KubeRayVersionTest(unittest.TestCase):
    def helm(self, *args, succeed=True):
        result = subprocess.run(
            ["helm", *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode == 0, succeed, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_dependency_uses_the_bundled_version_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            # Use Helm's YAML parser to resolve anchors in the production Chart.yaml.
            verifier = Path(directory) / "verifier"
            (verifier / "templates").mkdir(parents=True)
            (verifier / "Chart.yaml").write_text(
                "apiVersion: v2\nname: verifier\nversion: 0.0.0\n"
            )
            (verifier / "templates/verify.yaml").write_text(
                "{{- $chart := .Values.platformChart | fromYaml -}}\n"
                '{{- $bundled := index $chart.annotations "dynamo.nvidia.com/kuberay-version" '
                '| required "KubeRay version annotation is missing" -}}\n'
                '{{- $dependency := "" -}}\n'
                "{{- range $chart.dependencies -}}\n"
                '{{- if eq .name "kuberay-operator" -}}\n'
                "{{- $dependency = .version -}}\n"
                "{{- end -}}\n"
                "{{- end -}}\n"
                '{{- $dependency = required "KubeRay dependency is missing" $dependency -}}\n'
                "{{- if ne $bundled $dependency -}}\n"
                '{{- fail (printf "KubeRay dependency %s differs from version annotation %s" '
                "$dependency $bundled) -}}\n"
                "{{- end }}\n"
                "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: kuberay-version-verifier\n"
            )
            self.helm(
                "template",
                "verifier",
                str(verifier),
                "--set-file",
                f"platformChart={ROOT / 'Chart.yaml'}",
            )

    def platform(self, directory, bundled, minimum):
        """Build a platform chart with a stub bundled KubeRay pinned to bundled."""
        root = Path(directory) / "platform"
        (root / "templates").mkdir(parents=True)
        shutil.copy(ROOT / "values.yaml", root)
        for name in (
            "upgrade-preflight/kuberay-compatibility.yaml",
            "upgrade-preflight/_job.tpl",
            "validate-values.yaml",
            "_kuberay-validation.tpl",
        ):
            (root / "templates" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "templates" / name, root / "templates" / name)
        shutil.copytree(ROOT / "files", root / "files", symlinks=True)
        operator = root / "charts/dynamo-operator"
        (operator / "templates").mkdir(parents=True)
        for name in ("Chart.yaml", "values.yaml", "templates/_helpers.tpl"):
            shutil.copy(ROOT / "components/operator" / name, operator / name)
        kuberay = root / "charts/kuberay-operator"
        kuberay.mkdir()
        (kuberay / "Chart.yaml").write_text(
            f"apiVersion: v2\nname: kuberay-operator\nversion: {bundled}\n"
        )
        (root / "Chart.yaml").write_text(
            "apiVersion: v2\nname: platform\nversion: 0.0.0\n"
            "annotations:\n"
            f"  dynamo.nvidia.com/kuberay-version: &kuberayVersion {bundled}\n"
            f"  dynamo.nvidia.com/kuberay-min-version: {minimum}\n"
            "dependencies:\n"
            '  - name: dynamo-operator\n    version: "*"\n'
            "    condition: dynamo-operator.enabled\n"
            "  - name: kuberay-operator\n"
            "    version: *kuberayVersion\n"
            "    condition: global.kuberay.install\n"
        )
        self.assertFalse(any(path.is_symlink() for path in root.rglob("*")))
        return root

    def test_git_source_and_package_pass_the_minimum_without_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            bundled, minimum = "99.1.0", "99.0.0"
            root = self.platform(directory, bundled, minimum)

            # Keep KubeRay disabled, as it is for an externally managed installation.
            source = self.helm(
                "template",
                "dynamo",
                str(root),
                "--is-upgrade",
                "--set",
                "global.kuberay.enabled=true",
            )
            self.assertIn(f'            - "{minimum}"\n', source)
            self.assertNotIn(bundled, source)
            self.assertIn("check-kuberay-compatibility", source)

            self.helm("package", str(root), "--destination", directory)
            archive = Path(directory) / "platform-0.0.0.tgz"
            packaged = self.helm(
                "template",
                "dynamo",
                str(archive),
                "--is-upgrade",
                "--set",
                "global.kuberay.enabled=true",
            )
            self.assertIn(f'            - "{minimum}"\n', packaged)
            self.assertNotIn(bundled, packaged)
            self.assertIn("check-kuberay-compatibility", packaged)

    def test_reused_values_without_kuberay_settings_do_not_install_kuberay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.platform(directory, "99.0.0", "99.0.0")
            self.helm("template", "dynamo", str(root))

            # Helm enables a dependency whose condition path is absent, as with --reuse-values.
            output = self.helm(
                "template",
                "dynamo",
                str(root),
                "--set",
                "global.kuberay=null",
                succeed=False,
            )
            self.assertIn("global.kuberay.install is not true", output)
            self.assertIn("--reset-then-reuse-values", output)

            # Reuse values from a release that predates global.kuberay.
            values, removed = re.subn(
                r"(?m)^  kuberay:\n(?:    .*\n)+",
                "",
                (root / "values.yaml").read_text(),
            )
            self.assertEqual(removed, 1)
            (root / "values.yaml").write_text(values)
            self.helm("template", "dynamo", str(root), succeed=False)

            # The flags the error suggests let the same reused values render.
            self.helm(
                "template",
                "dynamo",
                str(root),
                "--set",
                "global.kuberay.install=false",
                "--set",
                "global.kuberay.enabled=false",
            )
