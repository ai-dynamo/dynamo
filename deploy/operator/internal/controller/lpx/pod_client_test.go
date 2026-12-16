// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"testing"

	v1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
)

func TestGraphPodClientObservesAcknowledgedPatches(t *testing.T) {
	for _, test := range []struct {
		name      string
		stale     bool
		omit      bool
		deleted   bool
		replaced  bool
		wantRetry bool
	}{
		{name: "fresh list"},
		{name: "stale list", stale: true, wantRetry: true},
		{name: "list precedes fresh Get", omit: true, wantRetry: true},
		{name: "deleted Pod needs no unrelated event", omit: true, deleted: true},
		{name: "replacement UID needs no unrelated event", omit: true, deleted: true, replaced: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx := t.Context()
			scheme := runtime.NewScheme()
			require.NoError(t, corev1.AddToScheme(scheme))
			require.NoError(t, v1alpha1.AddToScheme(scheme))
			pod := &corev1.Pod{}
			pod.Name, pod.Namespace, pod.UID, pod.ResourceVersion = "a", "test", "original", "1"
			old := pod.DeepCopy()
			base := fake.NewClientBuilder().WithScheme(scheme).WithObjects(pod).WithInterceptorFuncs(interceptor.Funcs{
				List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					if pods, ok := list.(*corev1.PodList); ok {
						if test.omit {
							pods.Items = nil
							return nil
						}
						if test.stale {
							pods.Items = []corev1.Pod{*old}
							return nil
						}
					}
					return c.List(ctx, list, opts...)
				},
			}).Build()
			r := newGraphReconciler(base)

			t.Log("An acknowledged stage patch is newer than the previous cached observation")
			pod.Annotations = map[string]string{cyborgPipelineStageAnnotation: "0"}
			require.NoError(t, r.Patch(ctx, pod, client.MergeFrom(old)))
			if test.deleted {
				require.NoError(t, base.Delete(ctx, pod))
			}
			if test.replaced {
				replacement := &corev1.Pod{}
				replacement.Name, replacement.Namespace, replacement.UID = pod.Name, pod.Namespace, "replacement"
				require.NoError(t, base.Create(ctx, replacement))
			}

			t.Log("LPX mapping and Node metadata reads do not wait for the Pod patch")
			require.NoError(t, r.List(ctx, &v1alpha1.LPXGraphDeploymentList{}, client.InNamespace(pod.Namespace)))
			nodes := &metav1.PartialObjectMetadataList{}
			nodes.SetGroupVersionKind(corev1.SchemeGroupVersion.WithKind("NodeList"))
			require.NoError(t, r.List(ctx, nodes))

			t.Log("Placement retries stale observations and accepts a fresh list or a missing UID")
			err := r.List(ctx, &corev1.PodList{}, client.InNamespace(pod.Namespace))
			if test.wantRetry {
				require.ErrorContains(t, err, "waiting to observe Pod test/a resource version "+pod.ResourceVersion)
			} else {
				require.NoError(t, err)
			}
		})
	}
}
