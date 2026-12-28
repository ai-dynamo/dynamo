// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package fakeregistry_test

import (
	"context"
	"net"
	"strconv"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genproto/googleapis/rpc/errdetails"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/encoding/prototext"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/timestamppb"

	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/api"
	mcsv1 "github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/api/gen/go/dynamo/mcs/v1"
	mcsapi "github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/api"
	regclock "github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/clock"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/metrics"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/store/memory"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/view"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/pkg/fakeregistry"
)

// startRegistry serves mcs-registry's handlers (internal/api over the memory
// store) at a fixed clock, the reference the fake is checked against.
func startRegistry(t *testing.T, now time.Time) clients {
	t.Helper()
	clk := regclock.NewFake(now)
	m := metrics.New(prometheus.NewRegistry())
	v := view.New(view.Options{Clock: clk, LeaseSkew: 2 * time.Second, Epoch: "e1", Metrics: m})
	hub := view.NewHub(v, view.HubOptions{Clock: clk, Metrics: m})
	srv := mcsapi.New(mcsapi.Options{Store: memory.New(), View: v, Hub: hub, Clock: clk, Region: "us-east-1", Version: "test"})
	lis := bufconn.Listen(1 << 20)
	gs := grpc.NewServer()
	srv.Register(gs)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(func() {
		hub.Close()
		gs.Stop()
	})
	conn, err := grpc.NewClient("passthrough:///mcs-registry",
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return lis.DialContext(ctx) }),
		grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	return clients{
		clusters: mcsv1.NewClusterServiceClient(conn),
		exports:  mcsv1.NewServiceExportServiceClient(conn),
		imports:  mcsv1.NewServiceImportServiceClient(conn),
		info:     mcsv1.NewServerInfoServiceClient(conn),
	}
}

// result is the outcome of one request, compared between the fake and the
// registry.
type result struct {
	code   codes.Code
	reason string
	resp   proto.Message
}

func outcome(resp proto.Message, err error) result {
	r := result{code: status.Code(err), resp: resp}
	if st, ok := status.FromError(err); ok {
		for _, d := range st.Details() {
			if info, ok := d.(*errdetails.ErrorInfo); ok {
				r.reason = info.GetReason()
			}
		}
	}
	return r
}

// TestMatchesRegistry runs one sequence of requests against the fake and
// against mcs-registry's handlers at the same clock and view epoch, and
// requires identical responses and errors: merged import fields, per-cluster
// conditions, defaults, port names, validation and lease expiry.
func TestMatchesRegistry(t *testing.T) {
	now := time.Date(2026, 10, 26, 12, 0, 0, 0, time.UTC)
	spec := func(ports ...*mcsv1.ServicePort) *mcsv1.ServiceExportSpec {
		return &mcsv1.ServiceExportSpec{
			Type:                    mcsv1.ServiceType_SERVICE_TYPE_CLUSTER_SET_IP,
			ExportCreationTimestamp: timestamppb.New(now.Add(-time.Hour)),
			InternalTrafficPolicy:   mcsv1.InternalTrafficPolicy_INTERNAL_TRAFFIC_POLICY_LOCAL,
			TrafficDistribution:     "PreferClose",
			Ports:                   ports,
		}
	}
	steps := []struct {
		name string
		call func(c clients) (proto.Message, error)
	}{
		{"register a", func(c clients) (proto.Message, error) {
			return c.clusters.RegisterCluster(ctx(t), &mcsv1.RegisterClusterRequest{Clusterset: cs, Cluster: "a", Region: "us-east-1"})
		}},
		{"register b", func(c clients) (proto.Message, error) {
			return c.clusters.RegisterCluster(ctx(t), &mcsv1.RegisterClusterRequest{Clusterset: cs, Cluster: "b", Region: "us-west-2"})
		}},
		{"invalid cluster name", func(c clients) (proto.Message, error) {
			return c.clusters.RegisterCluster(ctx(t), &mcsv1.RegisterClusterRequest{Clusterset: cs, Cluster: "Prod_East"})
		}},
		{"heartbeat without epoch", func(c clients) (proto.Message, error) {
			return c.clusters.HeartbeatCluster(ctx(t), &mcsv1.HeartbeatClusterRequest{Clusterset: cs, Cluster: "a"})
		}},
		{"export without spec", func(c clients) (proto.Message, error) {
			return c.exports.PutServiceExport(ctx(t), &mcsv1.PutServiceExportRequest{Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc"})
		}},
		{"export with unspecified type", func(c clients) (proto.Message, error) {
			s := spec(fakeregistry.TCPPort("http", 80))
			s.Type = mcsv1.ServiceType_SERVICE_TYPE_UNSPECIFIED
			return c.exports.PutServiceExport(ctx(t), &mcsv1.PutServiceExportRequest{Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc", Spec: s})
		}},
		{"export a, port without protocol", func(c clients) (proto.Message, error) {
			return c.exports.PutServiceExport(ctx(t), &mcsv1.PutServiceExportRequest{Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc",
				Spec: spec(&mcsv1.ServicePort{Name: "http", Port: 80})})
		}},
		{"export b, same port with protocol and a second http port", func(c clients) (proto.Message, error) {
			return c.exports.PutServiceExport(ctx(t), &mcsv1.PutServiceExportRequest{Clusterset: cs, Cluster: "b", Namespace: "ns", Name: "svc",
				Spec: spec(fakeregistry.TCPPort("http", 80), fakeregistry.TCPPort("http", 81))})
		}},
		{"endpoints without addresses", func(c clients) (proto.Message, error) {
			return c.exports.ReplaceEndpoints(ctx(t), &mcsv1.ReplaceEndpointsRequest{Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc",
				Endpoints: []*mcsv1.Endpoint{{Conditions: &mcsv1.EndpointConditions{Ready: true}}}})
		}},
		{"endpoints of a", func(c clients) (proto.Message, error) {
			return c.exports.ReplaceEndpoints(ctx(t), &mcsv1.ReplaceEndpointsRequest{Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc",
				Endpoints: []*mcsv1.Endpoint{{Addresses: []string{"10.0.0.1"}, Conditions: &mcsv1.EndpointConditions{Ready: true, Serving: true}}}})
		}},
		{"import", func(c clients) (proto.Message, error) {
			return c.imports.GetServiceImport(ctx(t), &mcsv1.GetServiceImportRequest{Clusterset: cs, Namespace: "ns", Name: "svc", IncludeEndpoints: true})
		}},
		{"exports of a", func(c clients) (proto.Message, error) {
			return c.exports.ListServiceExports(ctx(t), &mcsv1.ListServiceExportsRequest{Clusterset: cs, Cluster: "a"})
		}},
		{"clusters", func(c clients) (proto.Message, error) {
			return c.clusters.ListClusters(ctx(t), &mcsv1.ListClustersRequest{Clusterset: cs, IncludeExpired: true})
		}},
	}
	run := func(c clients) []result {
		var out []result
		for _, s := range steps {
			out = append(out, outcome(s.call(c)))
		}
		return out
	}
	_, fc := start(t, fakeregistry.WithClock(func() time.Time { return now }), fakeregistry.WithRefreshInterval(0),
		fakeregistry.WithViewEpoch("e1"), fakeregistry.WithRegion("us-east-1"))
	fake, reg := run(fc), run(startRegistry(t, now))
	for i, s := range steps {
		t.Run(s.name, func(t *testing.T) {
			assert.Equal(t, reg[i].code, fake[i].code)
			assert.Equal(t, reg[i].reason, fake[i].reason)
			assert.True(t, proto.Equal(reg[i].resp, fake[i].resp), "registry:\n%v\nfake:\n%v",
				prototext.Format(reg[i].resp), prototext.Format(fake[i].resp))
		})
	}
	assert.Equal(t, codes.InvalidArgument, fake[3].code, "a heartbeat without an epoch is invalid, not an epoch mismatch")
	si := fake[10].resp.(*mcsv1.GetServiceImportResponse).GetServiceImport()
	assert.Equal(t, mcsv1.InternalTrafficPolicy_INTERNAL_TRAFFIC_POLICY_LOCAL, si.GetInternalTrafficPolicy())
	assert.Equal(t, "PreferClose", si.GetTrafficDistribution())
}

// TestGenerationsMatchRegistry runs the same generation cases against the
// fake and against mcs-registry: an omitted generation is assigned
// (max(stored + 1, unix milliseconds)) and returned, so repeated writes
// without one are accepted with increasing generations; a writer's own
// generation must exceed the stored one.
func TestGenerationsMatchRegistry(t *testing.T) {
	now := time.Date(2026, 10, 26, 12, 0, 0, 0, time.UTC)
	ms := uint64(now.UnixMilli())
	impls := []struct {
		name  string
		start func(t *testing.T) clients
	}{
		{"fakeregistry", func(t *testing.T) clients {
			_, c := start(t, fakeregistry.WithClock(func() time.Time { return now }), fakeregistry.WithRefreshInterval(0))
			return c
		}},
		{"mcs-registry", func(t *testing.T) clients { return startRegistry(t, now) }},
	}
	for _, impl := range impls {
		t.Run(impl.name, func(t *testing.T) {
			c := impl.start(t)
			_, err := c.clusters.RegisterCluster(ctx(t), &mcsv1.RegisterClusterRequest{Clusterset: cs, Cluster: "a", Region: "us-east-1"})
			require.NoError(t, err)
			put := func(gen uint64) (uint64, error) {
				resp, err := c.exports.PutServiceExport(ctx(t), &mcsv1.PutServiceExportRequest{
					Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc", Generation: gen,
					Spec: fakeregistry.ServiceSpec(fakeregistry.TCPPort("http", 80)),
				})
				return resp.GetExport().GetGeneration(), err
			}
			replace := func(gen uint64) (uint64, error) {
				resp, err := c.exports.ReplaceEndpoints(ctx(t), &mcsv1.ReplaceEndpointsRequest{
					Clusterset: cs, Cluster: "a", Namespace: "ns", Name: "svc", Generation: gen,
					Endpoints: fakeregistry.ReadyEndpoints("10.0.0.1"),
				})
				return resp.GetGeneration(), err
			}
			stale := func(t *testing.T, err error, current uint64) {
				t.Helper()
				require.Equal(t, codes.FailedPrecondition, status.Code(err), "%v", err)
				info := errorInfo(t, err)
				assert.Equal(t, api.ReasonStaleGeneration, info.GetReason())
				assert.Equal(t, strconv.FormatUint(current, 10), info.GetMetadata()[api.MetadataCurrentGeneration])
			}

			t.Run("export", func(t *testing.T) {
				gen, err := put(0)
				require.NoError(t, err, "a first write without a generation is accepted")
				assert.Equal(t, ms, gen, "assigned from the server clock")
				gen, err = put(0)
				require.NoError(t, err, "a second write without a generation is accepted")
				assert.Equal(t, ms+1, gen, "stored + 1 when the clock has not moved")

				_, err = put(ms + 1)
				stale(t, err, ms+1)
				_, err = put(1)
				stale(t, err, ms+1)

				gen, err = put(ms + 10)
				require.NoError(t, err)
				assert.Equal(t, ms+10, gen, "a writer's generation is stored as sent")
				gen, err = put(0)
				require.NoError(t, err)
				assert.Equal(t, ms+11, gen, "assignment continues above the writer's generation")
			})

			t.Run("endpoints", func(t *testing.T) {
				gen, err := replace(0)
				require.NoError(t, err)
				assert.Equal(t, ms, gen)
				gen, err = replace(0)
				require.NoError(t, err)
				assert.Equal(t, ms+1, gen)

				_, err = replace(ms + 1)
				stale(t, err, ms+1)

				gen, err = replace(ms + 5)
				require.NoError(t, err)
				assert.Equal(t, ms+5, gen)
			})

			list, err := c.exports.ListServiceExports(ctx(t), &mcsv1.ListServiceExportsRequest{Clusterset: cs, Cluster: "a"})
			require.NoError(t, err)
			require.Len(t, list.GetExports(), 1)
			assert.Equal(t, ms+11, list.GetExports()[0].GetGeneration())
			assert.Equal(t, ms+5, list.GetExports()[0].GetEndpointsGeneration())
		})
	}
}
