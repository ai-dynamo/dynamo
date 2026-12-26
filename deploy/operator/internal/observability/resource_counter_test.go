/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package observability

import (
	"context"
	"reflect"
	"testing"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
)

type listRecordingClient struct {
	client.Client
	listed client.ObjectList
}

func (c *listRecordingClient) List(_ context.Context, list client.ObjectList, _ ...client.ListOption) error {
	c.listed = list
	return nil
}

func TestResourceCounterDoesNotNeedLeaderElection(t *testing.T) {
	counter := NewResourceCounter(fake.NewClientBuilder().Build(), nil)

	if counter.NeedLeaderElection() {
		t.Fatal("ResourceCounter must run on every replica")
	}
}

func TestDeploymentResourceCountersListV1Beta1(t *testing.T) {
	tests := []struct {
		name     string
		update   func(context.Context, client.Client, ExcludedNamespaces, logr.Logger)
		wantList client.ObjectList
	}{
		{
			name:     "DynamoGraphDeployment",
			update:   updateDynamoGraphDeploymentCounts,
			wantList: &v1beta1.DynamoGraphDeploymentList{},
		},
		{
			name:     "DynamoComponentDeployment",
			update:   updateDynamoComponentDeploymentCounts,
			wantList: &v1beta1.DynamoComponentDeploymentList{},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			c := &listRecordingClient{Client: fake.NewClientBuilder().Build()}
			test.update(context.Background(), c, nil, logr.Discard())

			if got, want := reflect.TypeOf(c.listed), reflect.TypeOf(test.wantList); got != want {
				t.Fatalf("listed %v, want %v", got, want)
			}
		})
	}
}

func TestCountResourcesByStateDeletesSeriesThatAreGone(t *testing.T) {
	tests := []struct {
		name  string
		ticks [][]v1beta1.DynamoGraphDeployment
		want  map[string]float64
	}{
		{
			name: "a state change moves the count to the new status",
			ticks: [][]v1beta1.DynamoGraphDeployment{
				{newDGD("a", "ns-a", v1beta1.DGDStatePending)},
				{newDGD("a", "ns-a", v1beta1.DGDStateSuccessful)},
			},
			want: map[string]float64{"ns-a/successful": 1},
		},
		{
			name: "deleting the last resource of a namespace removes its series",
			ticks: [][]v1beta1.DynamoGraphDeployment{
				{newDGD("a", "ns-a", v1beta1.DGDStatePending), newDGD("b", "ns-b", v1beta1.DGDStateSuccessful)},
				{newDGD("b", "ns-b", v1beta1.DGDStateSuccessful)},
			},
			want: map[string]float64{"ns-b/successful": 1},
		},
		{
			name: "a status that still has resources keeps its count",
			ticks: [][]v1beta1.DynamoGraphDeployment{
				{newDGD("a", "ns-a", v1beta1.DGDStatePending), newDGD("b", "ns-a", v1beta1.DGDStatePending)},
				{newDGD("a", "ns-a", v1beta1.DGDStatePending), newDGD("b", "ns-a", v1beta1.DGDStateSuccessful)},
			},
			want: map[string]float64{"ns-a/pending": 1, "ns-a/successful": 1},
		},
		{
			name: "deleting every resource removes every series",
			ticks: [][]v1beta1.DynamoGraphDeployment{
				{newDGD("a", "ns-a", v1beta1.DGDStatePending)},
				{},
			},
			want: map[string]float64{},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			resourceType := "test-" + t.Name()

			t.Log("count the resources on each tick")
			for _, items := range test.ticks {
				countResourcesByState(
					items,
					nil,
					resourceType,
					func(d *v1beta1.DynamoGraphDeployment) *v1beta1.DynamoGraphDeployment { return d },
				)
			}

			t.Log("only the resources of the last tick are exported")
			if got := resourceSeries(t, resourceType); !reflect.DeepEqual(got, test.want) {
				t.Fatalf("series = %v, want %v", got, test.want)
			}
		})
	}
}

func newDGD(name, namespace string, state v1beta1.DGDState) v1beta1.DynamoGraphDeployment {
	dgd := v1beta1.DynamoGraphDeployment{Name: name, Namespace: namespace}
	dgd.SetState(state)
	return dgd
}

// resourceSeries returns the exported resources_total series of resourceType, keyed by namespace/status.
func resourceSeries(t *testing.T, resourceType string) map[string]float64 {
	t.Helper()

	registry := prometheus.NewRegistry()
	registry.MustRegister(resourcesTotal)
	families, err := registry.Gather()
	if err != nil {
		t.Fatalf("gather: %v", err)
	}

	series := map[string]float64{}
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			if labels["resource_type"] == resourceType {
				series[labels["namespace"]+"/"+labels["status"]] = metric.GetGauge().GetValue()
			}
		}
	}
	return series
}
