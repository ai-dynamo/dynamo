//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"testing"

	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

func TestUpdateTestObjectRetriesAfterStatusWrite(t *testing.T) {
	t.Log("Store a Deployment whose spec and status will be edited by separate writers")
	env := sharedEnv.ForTest(t)
	c := env.Client()
	ctx := t.Context()
	labels := map[string]string{"app": "retry-update"}
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: "retry-update", Namespace: env.Namespace()},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name: "main", Image: "example.invalid/worker:1",
				}}},
			},
		},
	}
	require.NoError(t, c.Create(ctx, deployment))

	t.Log("Commit a status update between the first read and the spec write")
	key := client.ObjectKeyFromObject(deployment)
	object := &unstructured.Unstructured{}
	object.SetGroupVersionKind(appsv1.SchemeGroupVersion.WithKind("Deployment"))
	object.SetNamespace(key.Namespace)
	object.SetName(key.Name)
	attempts := 0
	require.NoError(t, updateTestObject(ctx, c, object, func(current *unstructured.Unstructured) error {
		attempts++
		if attempts == 1 {
			var concurrent appsv1.Deployment
			require.NoError(t, c.Get(ctx, key, &concurrent))
			concurrent.Status.Replicas = 1
			concurrent.Status.ReadyReplicas = 1
			require.NoError(t, c.Status().Update(ctx, &concurrent))
			require.NotEqual(t, current.GetResourceVersion(), concurrent.ResourceVersion)
		}
		return unstructured.SetNestedField(current.Object, int64(2), "spec", "replicas")
	}))

	t.Log("Verify the retry applied the spec edit and preserved the intervening status")
	require.Equal(t, 2, attempts)
	replicas, _, err := unstructured.NestedInt64(object.Object, "spec", "replicas")
	require.NoError(t, err)
	require.EqualValues(t, 2, replicas)
	ready, _, err := unstructured.NestedInt64(object.Object, "status", "readyReplicas")
	require.NoError(t, err)
	require.EqualValues(t, 1, ready)
}
