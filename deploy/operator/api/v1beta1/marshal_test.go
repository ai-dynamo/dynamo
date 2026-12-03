/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package v1beta1

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/google/go-cmp/cmp"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
)

// unmarshalToMap is a small helper so the assertions below read against the
// actual wire shape rather than Go struct re-decodes (which would silently
// re-introduce the artefacts the normalizer just removed).
func unmarshalToMap(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal json to map: %v", err)
	}
	return m
}

type embeddedJSONCollision struct {
	// +optional
	Same *struct{} `json:"same,omitempty"`
}

type outerJSONCollision struct {
	// +optional
	Same struct{} `json:"same,omitempty"`
	// +required
	embeddedJSONCollision
}

func TestNormalizeJSON_OuterFieldWinsEmbeddedCollision(t *testing.T) {
	normalized, err := normalizeV1Beta1JSON([]byte(`{"same":{}}`), reflect.TypeFor[outerJSONCollision]())
	if err != nil {
		t.Fatalf("normalize: %v", err)
	}
	if string(normalized) != "{}" {
		t.Fatalf("expected outer value-typed field to win collision and be stripped, got %s", string(normalized))
	}
}

func TestNormalizeJSON_PreservesLargeInteger(t *testing.T) {
	const raw = `{"spec":{"components":[{"podTemplate":{"spec":{"terminationGracePeriodSeconds":9007199254740993}}}]}}`

	t.Log("Normalize a DGD containing an int64 value beyond exact float64 precision")
	normalized, err := normalizeV1Beta1JSON([]byte(raw), reflect.TypeFor[DynamoGraphDeployment]())
	if err != nil {
		t.Fatalf("normalize: %v", err)
	}

	t.Log("Verify normalization preserves the original integer token")
	const want = `"terminationGracePeriodSeconds":9007199254740993`
	if !bytes.Contains(normalized, []byte(want)) {
		t.Fatalf("normalized JSON does not contain %s: %s", want, normalized)
	}
}

func TestRootMarshal_PreservesEmptyMetadata(t *testing.T) {
	tests := []struct {
		name string
		obj  any
	}{
		{
			name: "DynamoGraphDeployment",
			obj: &DynamoGraphDeployment{
				APIVersion: "nvidia.com/v1beta1",
				Kind:       "DynamoGraphDeployment",
			},
		},
		{
			name: "DynamoComponentDeployment",
			obj: &DynamoComponentDeployment{
				APIVersion: "nvidia.com/v1beta1",
				Kind:       "DynamoComponentDeployment",
			},
		},
		{
			name: "DynamoGraphDeploymentRequest",
			obj: &DynamoGraphDeploymentRequest{
				APIVersion: "nvidia.com/v1beta1",
				Kind:       "DynamoGraphDeploymentRequest",
			},
		},
		{
			name: "DynamoGraphDeploymentScalingAdapter",
			obj: &DynamoGraphDeploymentScalingAdapter{
				APIVersion: "nvidia.com/v1beta1",
				Kind:       "DynamoGraphDeploymentScalingAdapter",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Marshal a v1beta1 root object with empty metadata")
			raw, err := json.Marshal(tt.obj)
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}

			t.Log("Verify the root metadata envelope is preserved")
			root := unmarshalToMap(t, raw)
			metadata, found := root["metadata"]
			if !found {
				t.Fatalf("root metadata is missing from %s", raw)
			}
			metadataMap, ok := metadata.(map[string]any)
			if !ok {
				t.Fatalf("root metadata has type %T, want object", metadata)
			}
			if len(metadataMap) != 0 {
				t.Fatalf("root metadata = %v, want empty object", metadataMap)
			}
		})
	}
}

func TestDGDMarshal_PreservesForceScalingGroupPresence(t *testing.T) {
	tests := []struct {
		name        string
		value       *bool
		wantPresent bool
		wantValue   bool
	}{
		{name: "omitted"},
		{name: "explicit false", value: new(false), wantPresent: true},
		{name: "true", value: new(true), wantPresent: true, wantValue: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Marshal a DGD through the v1beta1 wire representation")
			dgd := &DynamoGraphDeployment{
				Spec: DynamoGraphDeploymentSpec{
					Components: []DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker",
						Experimental: &ExperimentalSpec{
							Grove: &GroveSpec{ForceScalingGroup: tt.value},
						},
					}},
				},
			}
			raw, err := json.Marshal(dgd)
			if err != nil {
				t.Fatalf("marshal DGD: %v", err)
			}

			t.Log("Verify explicit false remains distinguishable from an omitted field")
			root := unmarshalToMap(t, raw)
			components := root["spec"].(map[string]any)["components"].([]any)
			grove := components[0].(map[string]any)["experimental"].(map[string]any)["grove"].(map[string]any)
			got, present := grove["forceScalingGroup"]
			if present != tt.wantPresent {
				t.Fatalf("forceScalingGroup presence = %t, want %t; JSON: %s", present, tt.wantPresent, raw)
			}
			if present && got != tt.wantValue {
				t.Fatalf("forceScalingGroup = %v, want %t; JSON: %s", got, tt.wantValue, raw)
			}
		})
	}
}

// TestDGDMarshal_StripsEmptyPodTemplateMetadata locks in the fix for the
// kubectl-apply generation-bump regression: when the stored v1alpha1 object
// has no ExtraPodMetadata, the v1beta1 projection built by buildPodTemplateTo
// contains a zero-valued corev1.PodTemplateSpec.ObjectMeta, which vanilla
// Go json.Marshal would render as `"metadata": {}`. That artefact desyncs
// kubectl's last-applied-configuration diff from the live view and triggers
// a .metadata.generation bump on every `kubectl apply` of an unchanged
// manifest. After MarshalJSON normalization the key must be absent.
func TestDGDMarshal_StripsEmptyPodTemplateMetadata(t *testing.T) {
	dgd := &DynamoGraphDeployment{
		APIVersion: "nvidia.com/v1beta1",
		Kind:       "DynamoGraphDeployment",
		Name:       "sglang-agg", Namespace: "jsm",
		Spec: DynamoGraphDeploymentSpec{
			Components: []DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "decode",
					ComponentType: ComponentType("worker"),
					PodTemplate: &corev1.PodTemplateSpec{
						// Deliberately no ObjectMeta fields set: this
						// mirrors the ConvertTo output for a stored
						// v1alpha1 object with no ExtraPodMetadata.
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{
								{
									Name:  "main",
									Image: "my-registry/sglang-runtime:my-tag",
									Resources: corev1.ResourceRequirements{
										Limits: corev1.ResourceList{
											"nvidia.com/gpu": resource.MustParse("1"),
										},
									},
								},
							},
						},
					}},
			},
		},
	}

	b, err := json.Marshal(dgd)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	t.Logf("marshaled: %s", string(b))

	m := unmarshalToMap(t, b)
	svcs := m["spec"].(map[string]any)["components"].([]any)
	pt := svcs[0].(map[string]any)["podTemplate"].(map[string]any)
	if _, ok := pt["metadata"]; ok {
		t.Errorf("expected podTemplate.metadata to be absent after normalization, got: %v", pt["metadata"])
	}
}

// TestDGDMarshal_PreservesNonEmptyPodTemplateMetadata verifies that the
// normalizer only drops the empty-map case. A user who sets labels or
// annotations on podTemplate.metadata must still see that metadata in the
// serialized v1beta1 object, otherwise the operator would silently drop user
// intent through the webhook.
func TestDGDMarshal_PreservesNonEmptyPodTemplateMetadata(t *testing.T) {
	dgd := &DynamoGraphDeployment{
		Spec: DynamoGraphDeploymentSpec{
			Components: []DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "decode",
					PodTemplate: &corev1.PodTemplateSpec{
						Labels: map[string]string{"k": "v"},
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: "main", Image: "x"}},
						},
					}},
			},
		},
	}
	b, err := json.Marshal(dgd)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	pt := m["spec"].(map[string]any)["components"].([]any)[0].(map[string]any)["podTemplate"].(map[string]any)
	md, ok := pt["metadata"].(map[string]any)
	if !ok {
		t.Fatalf("expected podTemplate.metadata to be preserved when user set labels, got: %v", pt["metadata"])
	}
	labels, ok := md["labels"].(map[string]any)
	if !ok || labels["k"] != "v" {
		t.Errorf("expected labels.k == v, got %v", md["labels"])
	}
}

// TestDGDMarshal_StripsEmptyContainerResources covers the second source of
// Go-injected empty-map noise: corev1.Container.Resources is value-typed, so
// every container without explicit requests/limits picks up a `"resources":
// {}` in the marshaled output. Same generation-bump mechanism as
// podTemplate.metadata; same fix.
func TestDGDMarshal_StripsEmptyContainerResources(t *testing.T) {
	dgd := &DynamoGraphDeployment{
		Spec: DynamoGraphDeploymentSpec{
			Components: []DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "frontend",
					PodTemplate: &corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							InitContainers: []corev1.Container{
								{Name: "wait", Image: "busybox"},
							},
							Containers: []corev1.Container{
								{Name: "main", Image: "frontend"},
							},
						},
					}},
			},
		},
	}
	b, err := json.Marshal(dgd)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	spec := m["spec"].(map[string]any)["components"].([]any)[0].(map[string]any)["podTemplate"].(map[string]any)["spec"].(map[string]any)
	if c0, ok := spec["containers"].([]any)[0].(map[string]any); ok {
		if _, has := c0["resources"]; has {
			t.Errorf("expected empty resources to be stripped on containers[0], got: %v", c0["resources"])
		}
	}
	if c0, ok := spec["initContainers"].([]any)[0].(map[string]any); ok {
		if _, has := c0["resources"]; has {
			t.Errorf("expected empty resources to be stripped on initContainers[0], got: %v", c0["resources"])
		}
	}
}

// TestDGDMarshal_PreservesNonEmptyContainerResources ensures the resources
// pruner only drops `{}` and not maps with any of the known sub-fields set.
func TestDGDMarshal_PreservesNonEmptyContainerResources(t *testing.T) {
	dgd := &DynamoGraphDeployment{
		Spec: DynamoGraphDeploymentSpec{
			Components: []DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "worker",
					PodTemplate: &corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  "main",
								Image: "x",
								Resources: corev1.ResourceRequirements{
									Limits: corev1.ResourceList{
										"nvidia.com/gpu": resource.MustParse("1"),
									},
								},
							}},
						},
					}},
			},
		},
	}
	b, err := json.Marshal(dgd)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	c := m["spec"].(map[string]any)["components"].([]any)[0].(map[string]any)["podTemplate"].(map[string]any)["spec"].(map[string]any)["containers"].([]any)[0].(map[string]any)
	res, ok := c["resources"].(map[string]any)
	if !ok {
		t.Fatalf("expected resources to be preserved when limits are set, got: %v", c["resources"])
	}
	if limits, _ := res["limits"].(map[string]any); limits["nvidia.com/gpu"] != "1" {
		t.Errorf("limits[nvidia.com/gpu] = %v, want \"1\"", limits["nvidia.com/gpu"])
	}
}

// TestDCDMarshal_StripsEmptyPodTemplateMetadata mirrors the DGD test for the
// standalone DynamoComponentDeployment kind, which uses the same shared spec
// and therefore the same Go-encoder artefacts.
func TestDCDMarshal_StripsEmptyPodTemplateMetadata(t *testing.T) {
	dcd := &DynamoComponentDeployment{
		APIVersion: "nvidia.com/v1beta1",
		Kind:       "DynamoComponentDeployment",
		Name:       "c", Namespace: "n",
		Spec: DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: DynamoComponentDeploymentSharedSpec{
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{{
							Name:  "main",
							Image: "x",
							Resources: corev1.ResourceRequirements{
								Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")},
							},
						}},
					},
				},
			},
		},
	}
	b, err := json.Marshal(dcd)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	pt := m["spec"].(map[string]any)["podTemplate"].(map[string]any)
	if _, ok := pt["metadata"]; ok {
		t.Errorf("expected DCD podTemplate.metadata to be absent, got: %v", pt["metadata"])
	}
}

// TestDGDMarshal_PreservesMarkerSentinels is the regression test that
// protects presence-sensitive marker types from the normalization pass. The
// v1beta1 API uses deliberately empty structs whose *presence* opts a
// component into a feature: `ScalingAdapter` at
// `components[i].scalingAdapter: {}` (the DGDSA autoscaling path) and
// `FrontendReadinessGate` at
// `components[i].experimental.frontendReadinessGate: {}` (the frontend
// readiness gate). Because each field is declared as a POINTER (for example
// `*ScalingAdapter` with `,omitempty`), Go's encoder already elides it when
// nil, so any `{}` that makes it to the wire was put there intentionally by
// the user -- stripping it would silently turn an opt-in into an opt-out.
// The reflection-driven stripper keys on "value-typed struct field" to
// distinguish encoder artefacts from sentinels; this test asserts that
// rule holds.
func TestDGDMarshal_PreservesMarkerSentinels(t *testing.T) {
	tests := []struct {
		name      string
		component DynamoComponentDeploymentSharedSpec
		path      []string
	}{
		{
			name:      "scalingAdapter",
			component: DynamoComponentDeploymentSharedSpec{ScalingAdapter: &ScalingAdapter{}},
			path:      []string{"scalingAdapter"},
		},
		{
			name: "experimental.frontendReadinessGate",
			component: DynamoComponentDeploymentSharedSpec{
				Experimental: &ExperimentalSpec{FrontendReadinessGate: &FrontendReadinessGate{}},
			},
			path: []string{"experimental", "frontendReadinessGate"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Marshal a DGD whose component sets the marker to the empty object")
			component := tt.component
			component.ComponentName = "decode"
			component.PodTemplate = &corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "x"}}},
			}
			dgd := &DynamoGraphDeployment{
				Spec: DynamoGraphDeploymentSpec{
					Components: []DynamoComponentDeploymentSharedSpec{component},
				},
			}
			b, err := json.Marshal(dgd)
			if err != nil {
				t.Fatalf("marshal: %v", err)
			}
			t.Logf("marshaled: %s", string(b))

			t.Log("Verify the marker is still present as an empty object")
			m := unmarshalToMap(t, b)
			var sentinel any = m["spec"].(map[string]any)["components"].([]any)[0]
			for _, key := range tt.path {
				parent, isMap := sentinel.(map[string]any)
				if !isMap {
					t.Fatalf("expected an object above %q, got: %v", key, sentinel)
				}
				value, found := parent[key]
				if !found {
					t.Fatalf("expected %q to be preserved, but the field was stripped", key)
				}
				sentinel = value
			}
			if sentinelMap, isMap := sentinel.(map[string]any); !isMap || len(sentinelMap) != 0 {
				t.Errorf("expected %s to remain an empty object, got: %v", tt.name, sentinel)
			}
		})
	}
}

// TestMarshal_RoundTrip confirms two properties of the custom MarshalJSON:
//
//  1. Semantic equality: after one normalization pass the Go object is
//     preserved at `cmp.Diff` resolution across an arbitrary number of
//     further marshal/unmarshal cycles -- the pruning happens only at the
//     JSON boundary, not in the Go types.
//  2. Byte-level idempotency: re-marshaling the canonical form yields the
//     same bytes. This is the property kubectl apply relies on -- if the
//     second marshal reshuffled or re-injected an artefact, the CSA diff
//     against `last-applied-configuration` would bump `.metadata.generation`
//     again. We assert the invariant directly so any future regression in
//     the normalizer shows up here rather than in a live cluster.
//
// The "canonicalization" pass is necessary because some field types carry
// optional encoder caches that only the encode/decode cycle settles (for
// example, `resource.Quantity` lazily materializes its canonical string on
// first Marshal). Without that pre-pass `cmp.Diff` would flag a benign
// cache-population difference.
func TestMarshal_RoundTrip(t *testing.T) {
	orig := &DynamoGraphDeployment{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment",
		Name:      "agg",
		Namespace: "jsm",
		Labels:    map[string]string{"app": "dynamo"},
		Annotations: map[string]string{
			"kubectl.kubernetes.io/last-applied-configuration": "{}",
		},
		Spec: DynamoGraphDeploymentSpec{
			Components: []DynamoComponentDeploymentSharedSpec{
				{
					ComponentName: "decode",
					ComponentType: ComponentType("worker"),
					Replicas:      new(int32(2)),
					PodTemplate: &corev1.PodTemplateSpec{
						Labels: map[string]string{"role": "decode"},
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{
								Name:  "main",
								Image: "my-registry/sglang-runtime:my-tag",
								Env:   []corev1.EnvVar{{Name: "X", Value: "1"}},
								Resources: corev1.ResourceRequirements{
									Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")},
								},
							}},
						},
					}},
				{
					ComponentName:  "prefill",
					ScalingAdapter: &ScalingAdapter{},
					PodTemplate: &corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "x"}}},
					}},
			},
		},
	}

	// First pass: settle encoder-side caches (resource.Quantity, etc.) so
	// that the subsequent equality check compares canonical forms.
	b1, err := json.Marshal(orig)
	if err != nil {
		t.Fatalf("first marshal: %v", err)
	}
	var canonical DynamoGraphDeployment
	if err := json.Unmarshal(b1, &canonical); err != nil {
		t.Fatalf("first unmarshal: %v", err)
	}

	b2, err := json.Marshal(&canonical)
	if err != nil {
		t.Fatalf("second marshal: %v", err)
	}
	var back DynamoGraphDeployment
	if err := json.Unmarshal(b2, &back); err != nil {
		t.Fatalf("second unmarshal: %v", err)
	}

	if diff := cmp.Diff(canonical, back); diff != "" {
		t.Errorf("round-trip drift in Go objects (-canonical +back):\n%s", diff)
	}
	if !bytes.Equal(b1, b2) {
		t.Errorf("marshal not idempotent -- this is the exact property kubectl apply depends on.\nfirst:  %s\nsecond: %s", b1, b2)
	}
}

// TestDGDListMarshal_StripsArtifactsOnItems proves that the value-receiver
// MarshalJSON is actually invoked on list items. `encoding/json` encodes
// slice elements via non-addressable reflect.Values; a pointer-receiver
// MarshalJSON would silently fall back to the default struct encoder for
// these elements and reintroduce `metadata: {}` on every listed object --
// exactly the bug the fix is designed to prevent, just on List reads
// instead of Get reads. If this test fails, check that MarshalJSON is
// declared with a VALUE receiver on DynamoGraphDeployment.
func TestDGDListMarshal_StripsArtifactsOnItems(t *testing.T) {
	list := &DynamoGraphDeploymentList{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeploymentList",
		Items: []DynamoGraphDeployment{
			newDGDWithEmptyPodTemplateMetadata("agg-a"),
			newDGDWithEmptyPodTemplateMetadata("agg-b"),
		},
	}
	b, err := json.Marshal(list)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	items, ok := m["items"].([]any)
	if !ok || len(items) != 2 {
		t.Fatalf("items missing or wrong length: %v", m["items"])
	}
	for i, raw := range items {
		pt := raw.(map[string]any)["spec"].(map[string]any)["components"].([]any)[0].(map[string]any)["podTemplate"].(map[string]any)
		if _, has := pt["metadata"]; has {
			t.Errorf("items[%d] podTemplate.metadata should be stripped, got: %v", i, pt["metadata"])
		}
	}
}

// TestDCDListMarshal_StripsArtifactsOnItems is the DCD counterpart to
// TestDGDListMarshal_StripsArtifactsOnItems. Same receiver-kind regression
// guard, different root type.
func TestDCDListMarshal_StripsArtifactsOnItems(t *testing.T) {
	item := DynamoComponentDeployment{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoComponentDeployment",
		Name: "c", Namespace: "n",
		Spec: DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: DynamoComponentDeploymentSharedSpec{
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "x"}}},
				},
			},
		},
	}
	list := &DynamoComponentDeploymentList{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoComponentDeploymentList",
		Items: []DynamoComponentDeployment{item, item},
	}
	b, err := json.Marshal(list)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	items := m["items"].([]any)
	for i, raw := range items {
		pt := raw.(map[string]any)["spec"].(map[string]any)["podTemplate"].(map[string]any)
		if _, has := pt["metadata"]; has {
			t.Errorf("DCDList items[%d] podTemplate.metadata should be stripped, got: %v", i, pt["metadata"])
		}
	}
}

// TestDGDRListMarshal_NoArtifactsInRootFields sanity-checks that a DGDR
// list item is normalized by the custom MarshalJSON. DGDR has no embedded
// PodTemplateSpec today, so there is no `podTemplate.metadata` on its wire
// shape; instead we assert that none of the root-level Go-encoder artefact
// patterns we know about (empty `metadata` on the top-level TypeMeta-bearing
// struct, empty `status`) sneak in. The test's real value is guarding the
// value-receiver contract for the third root kind.
func TestDGDRListMarshal_NoArtifactsInRootFields(t *testing.T) {
	item := DynamoGraphDeploymentRequest{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeploymentRequest",
		Name: "req", Namespace: "ns",
		Spec: DynamoGraphDeploymentRequestSpec{Model: "m"},
	}
	list := &DynamoGraphDeploymentRequestList{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeploymentRequestList",
		Items: []DynamoGraphDeploymentRequest{item},
	}
	b, err := json.Marshal(list)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	items := m["items"].([]any)
	root := items[0].(map[string]any)
	// metav1.ObjectMeta is value-typed on the root, but a non-empty
	// ObjectMeta (Name/Namespace set) must still appear on the wire.
	if _, ok := root["metadata"]; !ok {
		t.Errorf("DGDR list item: populated metadata should be preserved, got root=%v", root)
	}
	// Status is a value-typed struct with no fields set; it should be
	// stripped by the normalizer, proving MarshalJSON fired on the item.
	if _, ok := root["status"]; ok {
		t.Errorf("DGDR list item: empty status should be stripped (value-receiver MarshalJSON not firing?), got: %v", root["status"])
	}
}

// TestDGDRMarshal_PreservesUnknownFieldsPayload locks in the unknown-fields
// contract for `runtime.RawExtension`-bearing fields (which carry
// `+kubebuilder:pruning:PreserveUnknownFields` on the type definition).
// The normalizer's reflection walk descends into named Go fields only;
// payloads stored as RawExtension are opaque to our Go type tree and must
// be passed through byte-identical so that consumer-defined empty objects
// (e.g. `spec.nested.empty: {}` inside a user-supplied DGD override) are
// not mistaken for encoder artefacts and stripped.
func TestDGDRMarshal_PreservesUnknownFieldsPayload(t *testing.T) {
	payload := json.RawMessage(`{"apiVersion":"nvidia.com/v1alpha1","kind":"DynamoGraphDeployment","spec":{"services":{"decode":{"extraPodSpec":{"marker":{}}}}}}`)
	dgdr := &DynamoGraphDeploymentRequest{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeploymentRequest",
		Name: "req", Namespace: "ns",
		Spec: DynamoGraphDeploymentRequestSpec{
			Model: "meta-llama/Llama-3-8B",
			Overrides: &OverridesSpec{
				DGD: &runtime.RawExtension{Raw: payload},
			},
		},
	}
	b, err := json.Marshal(dgdr)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	m := unmarshalToMap(t, b)
	dgd := m["spec"].(map[string]any)["overrides"].(map[string]any)["dgd"].(map[string]any)
	if dgd["apiVersion"] != "nvidia.com/v1alpha1" || dgd["kind"] != "DynamoGraphDeployment" {
		t.Fatalf("RawExtension payload apiVersion/kind mangled: %v", dgd)
	}
	decode := dgd["spec"].(map[string]any)["services"].(map[string]any)["decode"].(map[string]any)
	extra := decode["extraPodSpec"].(map[string]any)
	marker, ok := extra["marker"]
	if !ok {
		t.Fatalf("user-supplied `marker: {}` inside RawExtension payload was stripped; the normalizer must not descend into unknown-field payloads")
	}
	if mm, isMap := marker.(map[string]any); !isMap || len(mm) != 0 {
		t.Errorf("expected marker to remain {}, got: %v", marker)
	}
}

// newDGDWithEmptyPodTemplateMetadata is a compact DGD builder used by the
// list-item tests. The shape deliberately matches what the v1alpha1 -> v1beta1
// conversion pipeline produces for a stored object with no ExtraPodMetadata:
// an all-zero PodTemplateSpec.ObjectMeta that a vanilla encoder would emit
// as `"metadata": {}`.
func newDGDWithEmptyPodTemplateMetadata(name string) DynamoGraphDeployment {
	return DynamoGraphDeployment{
		APIVersion: "nvidia.com/v1beta1", Kind: "DynamoGraphDeployment",
		Name: name, Namespace: "jsm",
		Spec: DynamoGraphDeploymentSpec{
			Components: []DynamoComponentDeploymentSharedSpec{{
				ComponentName: "decode",
				PodTemplate: &corev1.PodTemplateSpec{
					Spec: corev1.PodSpec{
						Containers: []corev1.Container{{
							Name:  "main",
							Image: "my-registry/sglang-runtime:my-tag",
							Resources: corev1.ResourceRequirements{
								Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")},
							},
						}},
					},
				}}},
		},
	}
}

// BenchmarkMarshal_DGD_Aggregate records a per-op cost baseline for the
// reflection-driven normalization. The shape mirrors a realistic
// aggregated-serve DGD (one service, one container, resource limits set)
// so future refactors can detect unintended regressions in either the
// cached field-lookup path or the map round-trip.
func BenchmarkMarshal_DGD_Aggregate(b *testing.B) {
	dgd := newDGDWithEmptyPodTemplateMetadata("agg")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := json.Marshal(&dgd); err != nil {
			b.Fatal(err)
		}
	}
}
