/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"testing"
	"time"

	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commonconsts "github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/events"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func newGroveMultinodePod(name, component, pcsgReplica string, age time.Duration, restarts int32) *corev1.Pod {
	labels := map[string]string{
		commonconsts.KubeLabelDynamoGraphDeploymentName: "graph",
		commonconsts.KubeLabelDynamoComponent:           component,
	}
	if pcsgReplica != "" {
		labels[groveLabelPCSG] = "graph-0-" + component
		labels[groveLabelPCSGReplicaIndex] = pcsgReplica
	}
	return &corev1.Pod{
		Name:              name,
		Namespace:         cascadeTestNamespace,
		Labels:            labels,
		CreationTimestamp: metav1.NewTime(time.Now().Add(-age)),
		Status: corev1.PodStatus{
			ContainerStatuses: []corev1.ContainerStatus{{Name: "main", RestartCount: restarts}},
		},
	}
}

func TestGroveMultinodeRestart_RecreatesOnlyOptedInReplica(t *testing.T) {
	multinode := nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Multinode:     &nvidiacomv1beta1.MultinodeSpec{NodeCount: 2},
	}
	failover := multinode
	failover.Experimental = &nvidiacomv1beta1.ExperimentalSpec{
		Failover: &nvidiacomv1beta1.FailoverSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
	}
	standaloneGMS := nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{
		ComponentName: "worker",
		Experimental: &nvidiacomv1beta1.ExperimentalSpec{
			GPUMemoryService: &nvidiacomv1beta1.GPUMemoryServiceSpec{Mode: nvidiacomv1beta1.GMSModeInterPod},
		},
	}
	allPods := []string{"wkr-0-ldr", "wkr-0-wkr", "wkr-1-ldr", "frontend"}
	for _, tc := range []struct {
		name          string
		optIn         string
		component     nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec
		triggerAge    time.Duration
		wantRequeue   bool
		wantRemaining []string
	}{
		{name: "opted in", optIn: "true", component: multinode, triggerAge: time.Hour, wantRemaining: []string{"wkr-1-ldr", "frontend"}},
		{name: "not opted in", component: multinode, triggerAge: time.Hour, wantRemaining: allPods},
		{name: "failover GMS", optIn: "true", component: failover, triggerAge: time.Hour, wantRemaining: allPods},
		{name: "standalone GMS", optIn: "true", component: standaloneGMS, triggerAge: time.Hour, wantRemaining: allPods},
		{name: "within cooldown", optIn: "true", component: multinode, triggerAge: time.Second, wantRequeue: true, wantRemaining: allPods},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Seed a DGD and multi-replica Grove Pods, then reconcile a restarted leader")
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:        "graph",
				Namespace:   cascadeTestNamespace,
				Annotations: map[string]string{commonconsts.KubeAnnotationGroveRecreateGroupOnPodRestart: tc.optIn},
				Spec:        nvidiacomv1beta1.DynamoGraphDeploymentSpec{Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{tc.component}},
			}
			scheme := runtime.NewScheme()
			require.NoError(t, corev1.AddToScheme(scheme))
			require.NoError(t, nvidiacomv1beta1.AddToScheme(scheme))
			c := fake.NewClientBuilder().WithScheme(scheme).WithObjects(
				dgd,
				newGroveMultinodePod("wkr-0-ldr", "worker", "0", tc.triggerAge, 1),
				newGroveMultinodePod("wkr-0-wkr", "worker", "0", time.Hour, 0),
				newGroveMultinodePod("wkr-1-ldr", "worker", "1", time.Hour, 0),
				newGroveMultinodePod("frontend", "frontend", "", time.Hour, 0),
			).Build()
			r := &groveMultinodeRestartReconciler{Client: c, recorder: events.NewFakeRecorder(1)}

			res, err := r.Reconcile(context.Background(), ctrl.Request{Name: "wkr-0-ldr", Namespace: cascadeTestNamespace})
			require.NoError(t, err)
			assert.Equal(t, tc.wantRequeue, res.RequeueAfter > 0)

			t.Log("Verify only the expected Pods remain")
			var pods corev1.PodList
			require.NoError(t, c.List(context.Background(), &pods, client.InNamespace(cascadeTestNamespace)))
			var remaining []string
			for i := range pods.Items {
				remaining = append(remaining, pods.Items[i].Name)
			}
			assert.ElementsMatch(t, tc.wantRemaining, remaining)
		})
	}
}
