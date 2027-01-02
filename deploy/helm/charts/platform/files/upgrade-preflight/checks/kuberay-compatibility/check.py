# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only external KubeRay check for the Helm pre-install/pre-upgrade Job."""

import re
import sys

# The operator's KubeRay integration needs these ray.io/v1 APIs. Helm never upgrades CRDs, so
# check them directly instead of assuming they match the controller.
CRDS = ("rayclusters.ray.io", "rayjobs.ray.io")
CRD_SOURCE = "github.com/ray-project/kuberay/ray-operator/config/crd"


def version(tag):
    # Recognize KubeRay release tags; release-candidate, nightly, commit, and fork tags are unverifiable.
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", tag)
    if not match:
        raise ValueError(
            f"Unverifiable KubeRay version {tag!r}; use a release-tagged image"
        )
    return tuple(int(part) for part in match.groups())


def bundled(item, release_namespace, release):
    # Report whether a Deployment is this release's bundled KubeRay. It still runs during the
    # pre-upgrade hook of the upgrade that turns off global.kuberay.install, which then deletes it.
    metadata = item["metadata"]
    annotations = metadata.get("annotations", {})
    if not (
        annotations.get("meta.helm.sh/release-name")
        and annotations.get("meta.helm.sh/release-namespace")
    ):
        # Do not treat a possibly owned controller with stripped annotations as external.
        return (
            metadata.get("namespace") == release_namespace
            and metadata.get("labels", {}).get("app.kubernetes.io/instance") == release
        )
    return (
        metadata.get("namespace") == release_namespace
        and annotations.get("meta.helm.sh/release-name") == release
        and annotations.get("meta.helm.sh/release-namespace") == release_namespace
    )


def check(get, minimum, namespace="", deployment="", release_namespace="", release=""):
    scope = f"/namespaces/{namespace}" if namespace else ""
    path = f"/apis/apps/v1{scope}/deployments"
    candidates = [get(f"{path}/{deployment}")] if deployment else get(path)["items"]
    controllers = [
        (item, container)
        for item in candidates
        if not bundled(item, release_namespace, release)
        for container in item["spec"]["template"]["spec"]["containers"]
        if container["name"] == "kuberay-operator"
    ]
    if not controllers:
        raise ValueError(
            "Found no KubeRay controller: no Deployment outside this Helm release runs a "
            f"kuberay-operator container. Install KubeRay {minimum} or later as a Deployment with a kuberay-operator container"
        )
    if len(controllers) > 1:
        raise ValueError(
            f"Found {len(controllers)} KubeRay controllers; select one with "
            "upgradePreflight.checks.kuberayCompatibility.namespace and upgradePreflight.checks.kuberayCompatibility.deploymentName"
        )
    controller, container = controllers[0]
    image = container["image"].split("@", 1)[0].rsplit("/", 1)[-1]
    tag = image.split(":", 1)[1] if ":" in image else ""
    if version(tag) < version(minimum):
        raise ValueError(
            f"External KubeRay {tag} is incompatible. Upgrade KubeRay and its CRDs to {minimum} or later"
        )

    # Check the CRDs before the rollout, because a controller without its CRDs never becomes
    # available. KubeRay tags its CRD sources with the release tag of the matching controller.
    ref = "v" + tag.lstrip("v")
    for name in CRDS:
        crd = get(
            f"/apis/apiextensions.k8s.io/v1/customresourcedefinitions/{name}",
            missing_ok=True,
        )
        if crd is None:
            raise ValueError(
                f"CRD {name} is not installed. Create the CRDs of KubeRay {tag}: "
                f'kubectl create -k "{CRD_SOURCE}?ref={ref}"'
            )
        versions = crd.get("spec", {}).get("versions", [])
        if not any(v["name"] == "v1" and v.get("served") for v in versions):
            raise ValueError(
                f"CRD {name} does not serve ray.io/v1. Replace the CRDs with those of KubeRay "
                f'{tag}: kubectl replace -k "{CRD_SOURCE}?ref={ref}"'
            )

    # Do not accept a new desired image while an older controller is still running.
    status = controller.get("status", {})
    replicas = controller["spec"].get("replicas", 1)
    if (
        controller["metadata"].get("deletionTimestamp")
        or replicas < 1
        or status.get("observedGeneration", 0) < controller["metadata"]["generation"]
        or any(
            status.get(key, 0) != replicas
            for key in ("replicas", "updatedReplicas", "availableReplicas")
        )
    ):
        raise ValueError(
            "KubeRay rollout is incomplete; wait for it to finish, then retry"
        )

    print(
        f"KubeRay {tag}: controller version compatible; CRDs serve ray.io/v1; rollout complete."
    )


def main():
    get = globals()["kubernetes_client"]()
    check(get, *sys.argv[1:])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(
            f"KubeRay preflight failed: {error}. Check KubeRay installation and preflight read permissions."
        )
