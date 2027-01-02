# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

{{/* Helm annotations distinguish owned dependencies from similarly labelled external controllers. */}}
{{- define "dynamo-platform.kuberay.owner" -}}
{{- $annotations := dig "metadata" "annotations" dict .deployment | default dict -}}
{{- $labels := dig "metadata" "labels" dict .deployment | default dict -}}
{{- $kuberay := false -}}
{{- range .deployment.spec.template.spec.containers -}}
  {{- if eq .name "kuberay-operator" -}}{{- $kuberay = true -}}{{- end -}}
{{- end -}}
{{- if and $kuberay (eq .deployment.metadata.namespace .root.Release.Namespace) -}}
{{- if and
    (eq (get $annotations "meta.helm.sh/release-name") .root.Release.Name)
    (eq (get $annotations "meta.helm.sh/release-namespace") .root.Release.Namespace) -}}
owned
{{- else if and (eq (get $labels "app.kubernetes.io/instance") .root.Release.Name)
    (or (not (get $annotations "meta.helm.sh/release-name")) (not (get $annotations "meta.helm.sh/release-namespace"))) -}}
unknown
{{- end -}}
{{- end -}}
{{- end -}}

{{/* A live empty list has a kind; offline lookup returns an empty map. */}}
{{- define "dynamo-platform.kuberay.upgradeState" -}}
{{- $state := dict "live" false "bundled" false "uncertain" false -}}
{{- $kuberay := dig "kuberay" dict (.Values.global | default dict) -}}
{{- if and .Release.IsUpgrade (or ($kuberay.install | default false) ($kuberay.enabled | default false)) -}}
  {{- $deployments := lookup "apps/v1" "Deployment" .Release.Namespace "" -}}
  {{- if eq (get $deployments "kind") "DeploymentList" -}}
    {{- $_ := set $state "live" true -}}
    {{- range $deployments.items -}}
      {{- $owner := include "dynamo-platform.kuberay.owner" (dict "root" $ "deployment" .) -}}
      {{- if eq $owner "owned" -}}
        {{- $_ := set $state "bundled" true -}}
      {{- else if eq $owner "unknown" -}}
        {{- $_ := set $state "uncertain" true -}}
      {{- end -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- toJson $state -}}
{{- end -}}

{{- define "dynamo-platform.kuberay.crds" -}}
{{- $crds := dict -}}
{{- range list "rayclusters.ray.io" "rayjobs.ray.io" -}}
  {{- $_ := set $crds . (lookup "apiextensions.k8s.io/v1" "CustomResourceDefinition" "" .) -}}
{{- end -}}
{{- toJson $crds -}}
{{- end -}}

{{- define "dynamo-platform.kuberay.validateCRDs" -}}
{{- range $name := list "rayclusters.ray.io" "rayjobs.ray.io" -}}
  {{- $crd := index $.crds $name -}}
  {{- if not $crd -}}
    {{- fail (printf "KubeRay CRD %s is not installed. Create the CRDs before upgrading: kubectl create -k \"github.com/ray-project/kuberay/ray-operator/config/crd?ref=v%s\"" $name (trimPrefix "v" $.version)) -}}
  {{- end -}}
  {{- $served := false -}}
  {{- range $crd.spec.versions -}}
    {{- if and (eq .name "v1") .served -}}{{- $served = true -}}{{- end -}}
  {{- end -}}
  {{- if not $served -}}
    {{- fail (printf "KubeRay CRD %s does not serve ray.io/v1. Replace the CRDs before upgrading: kubectl replace -k \"github.com/ray-project/kuberay/ray-operator/config/crd?ref=v%s\"" $name (trimPrefix "v" $.version)) -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{/* Keep this policy aligned with files/upgrade-preflight/checks/kuberay-compatibility/check.py. */}}
{{- define "dynamo-platform.kuberay.validateExternal" -}}
{{- $controllers := list -}}
{{- range $deployment := .deployments -}}
  {{- if not (include "dynamo-platform.kuberay.owner" (dict "root" $.root "deployment" $deployment)) -}}
    {{- range $deployment.spec.template.spec.containers -}}
      {{- if eq .name "kuberay-operator" -}}
        {{- $controllers = append $controllers (dict "deployment" $deployment "container" .) -}}
      {{- end -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- if not $controllers -}}
  {{- fail "Found no KubeRay controller outside this Helm release. Install a compatible external controller before disabling global.kuberay.install." -}}
{{- end -}}
{{- if gt (len $controllers) 1 -}}
  {{- fail (printf "Found %d KubeRay controllers; select one with upgradePreflight.checks.kuberayCompatibility.namespace and upgradePreflight.checks.kuberayCompatibility.deploymentName" (len $controllers)) -}}
{{- end -}}
{{- $match := first $controllers -}}
{{- $image := first (splitList "@" $match.container.image) -}}
{{- $basename := last (splitList "/" $image) -}}
{{- $parts := splitList ":" $basename -}}
{{- $tag := "" -}}
{{- if eq (len $parts) 2 -}}{{- $tag = last $parts -}}{{- end -}}
{{- if not (regexMatch "^v?[0-9]+\\.[0-9]+\\.[0-9]+$" $tag) -}}
  {{- fail (printf "Unverifiable KubeRay version %q; use a release-tagged controller image" $tag) -}}
{{- end -}}
{{- if semverCompare (printf "<%s" .minimum) (trimPrefix "v" $tag) -}}
  {{- fail (printf "External KubeRay %s is incompatible; upgrade to %s or later" $tag .minimum) -}}
{{- end -}}
{{- include "dynamo-platform.kuberay.validateCRDs" (dict "crds" .crds "version" $tag) -}}
{{- $deployment := $match.deployment -}}
{{- $replicas := int (dig "spec" "replicas" 1 $deployment) -}}
{{- $generation := int $deployment.metadata.generation -}}
{{- $status := $deployment.status | default dict -}}
{{- if or $deployment.metadata.deletionTimestamp (lt $replicas 1)
    (lt (int (get $status "observedGeneration")) $generation)
    (ne (int (get $status "replicas")) $replicas)
    (ne (int (get $status "updatedReplicas")) $replicas)
    (ne (int (get $status "availableReplicas")) $replicas) -}}
  {{- fail "KubeRay rollout is incomplete; wait for it to finish before disabling global.kuberay.install" -}}
{{- end -}}
{{- end -}}

{{- define "dynamo-platform.kuberay.validateMigration" -}}
{{- $operator := index .Values "dynamo-operator" | default dict -}}
{{- $config := dig "upgradePreflight" "checks" "kuberayCompatibility" dict $operator -}}
{{- $namespace := $config.namespace | default "" -}}
{{- $name := $config.deploymentName | default "" -}}
{{- if and $name (not $namespace) -}}
  {{- fail "upgradePreflight.checks.kuberayCompatibility.namespace is required when upgradePreflight.checks.kuberayCompatibility.deploymentName is set" -}}
{{- end -}}
{{- $deployments := list -}}
{{- if $name -}}
  {{- $deployment := lookup "apps/v1" "Deployment" $namespace $name -}}
  {{- if $deployment -}}{{- $deployments = list $deployment -}}{{- end -}}
{{- else -}}
  {{- $list := lookup "apps/v1" "Deployment" $namespace "" -}}
  {{- $deployments = $list.items | default list -}}
{{- end -}}
{{- include "dynamo-platform.kuberay.validateExternal" (dict "root" . "deployments" $deployments
    "minimum" (index .Chart.Annotations "dynamo.nvidia.com/kuberay-min-version")
    "crds" (include "dynamo-platform.kuberay.crds" . | fromJson)) -}}
{{- end -}}

{{- define "dynamo-platform.kuberay.validateUpgrade" -}}
{{- $kuberay := dig "kuberay" dict (.Values.global | default dict) -}}
{{- $operator := index .Values "dynamo-operator" | default dict -}}
{{- $state := include "dynamo-platform.kuberay.upgradeState" . | fromJson -}}
{{- if $state.live -}}
  {{- if $kuberay.install -}}
    {{- include "dynamo-platform.kuberay.validateCRDs" (dict
        "version" (index .Chart.Annotations "dynamo.nvidia.com/kuberay-version")
        "crds" (include "dynamo-platform.kuberay.crds" . | fromJson)) -}}
  {{- else if and $operator.enabled $kuberay.enabled -}}
    {{- if $state.uncertain -}}
      {{- fail "KubeRay ownership annotations are incomplete; restore its Helm release annotations before changing the installation mode" -}}
    {{- end -}}
    {{- if $state.bundled -}}
      {{- include "dynamo-platform.kuberay.validateMigration" . -}}
    {{- end -}}
  {{- end -}}
{{- end -}}
{{- end -}}
