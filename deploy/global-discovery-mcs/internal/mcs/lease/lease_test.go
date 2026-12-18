// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lease_test

import (
	"context"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr/testr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/durationpb"

	mcsv1 "github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/api/gen/go/dynamo/mcs/v1"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/mcs/lease"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/mcs/mcstest"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/mcs/metrics"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/pkg/client"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/pkg/fakeregistry"
)

type harness struct {
	fakeReg *mcstest.Registry
	lease   *lease.Lease
	reg     *prometheus.Registry

	mu   sync.Mutex
	regs []bool
}

func (h *harness) registrations() []bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]bool(nil), h.regs...)
}

func start(t *testing.T, deregister bool) (*harness, context.CancelFunc, chan error) {
	t.Helper()
	h := &harness{fakeReg: mcstest.StartRegistry(t), reg: prometheus.NewRegistry()}
	m := metrics.New()
	require.NoError(t, m.Register(h.reg))
	h.lease = lease.New(lease.Options{
		Registry:             h.fakeReg.Client,
		Identity:             mcstest.Identity(),
		TTL:                  300 * time.Millisecond,
		AgentID:              "pod-0",
		AgentVersion:         "test",
		DeregisterOnShutdown: deregister,
		Metrics:              m,
		Logger:               testr.New(t),
		OnRegistered: func(first bool) {
			h.mu.Lock()
			defer h.mu.Unlock()
			h.regs = append(h.regs, first)
		},
		Backoff: client.Backoff{Initial: 10 * time.Millisecond, Max: 50 * time.Millisecond, Multiplier: 2},
	})
	assert.True(t, h.lease.NeedLeaderElection())
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- h.lease.Start(ctx) }()
	t.Cleanup(func() {
		cancel()
		if err := <-done; err != nil {
			t.Logf("lease stopped: %v", err)
		}
	})
	return h, cancel, done
}

func (h *harness) cluster(t *testing.T) (*mcsv1.Cluster, error) {
	t.Helper()
	resp, err := h.fakeReg.Client.Clusters().Get(mcstest.Ctx(t), &mcsv1.GetClusterRequest{Clusterset: mcstest.ClusterSet, Cluster: mcstest.Cluster})
	return resp.GetCluster(), err
}

func TestRegisterAndHeartbeat(t *testing.T) {
	h, _, _ := start(t, false)
	require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
	assert.True(t, h.lease.Registered())
	c, err := h.cluster(t)
	require.NoError(t, err)
	assert.Equal(t, h.lease.Epoch(), c.GetLease().GetEpoch())
	assert.Equal(t, "pod-0", c.GetAgentId())
	assert.Equal(t, mcstest.Region, c.GetRegion())
	require.Eventually(t, func() bool { return h.fakeReg.Server.CallCount("HeartbeatCluster") >= 3 }, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, []bool{true}, h.registrations())
	assert.Equal(t, 1.0, mcstest.MetricValue(t, h.reg, "dynamo_mcs_controller_cluster_registered", nil))
	assert.Equal(t, 1.0, mcstest.MetricValue(t, h.reg, "dynamo_mcs_controller_registrations_total", map[string]string{"result": "success"}))
}

func TestReregistersWhenTheLeaseIsLost(t *testing.T) {
	h, _, _ := start(t, false)
	require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
	first := h.lease.Epoch()

	// Another registration takes the lease: ABORTED LEASE_EPOCH_MISMATCH.
	_, err := h.fakeReg.Client.Clusters().Register(mcstest.Ctx(t), &mcsv1.RegisterClusterRequest{Clusterset: mcstest.ClusterSet, Cluster: mcstest.Cluster})
	require.NoError(t, err)
	h.lease.Kick()
	require.Eventually(t, func() bool { return len(h.registrations()) == 2 }, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, []bool{true, false}, h.registrations())
	assert.Greater(t, h.lease.Epoch(), first)
	assert.Equal(t, 1.0, mcstest.MetricValue(t, h.reg, "dynamo_mcs_controller_heartbeat_failures_total", map[string]string{"reason": "epoch_mismatch"}))

	// The registry forgets the cluster: NOT_FOUND.
	h.fakeReg.Server.RemoveCluster(mcstest.ClusterSet, mcstest.Cluster)
	h.lease.Kick()
	require.Eventually(t, func() bool { return len(h.registrations()) == 3 }, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, 1.0, mcstest.MetricValue(t, h.reg, "dynamo_mcs_controller_heartbeat_failures_total", map[string]string{"reason": "not_registered"}))
	_, err = h.cluster(t)
	require.NoError(t, err)
}

func TestTransientFailuresKeepTheLease(t *testing.T) {
	h, _, _ := start(t, false)
	require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
	for range 4 {
		h.fakeReg.Server.FailNext("HeartbeatCluster", codes.Internal)
	}
	h.lease.Kick()
	require.Eventually(t, func() bool {
		return mcstest.MetricValue(t, h.reg, "dynamo_mcs_controller_heartbeat_failures_total", map[string]string{"reason": "error"}) >= 4
	}, 5*time.Second, 10*time.Millisecond)
	assert.True(t, h.lease.Registered())
	assert.Equal(t, []bool{true}, h.registrations())
}

// A TTL without a successful heartbeat drops the lease, so readiness and the
// cluster_registered gauge report it, then registers again with a resend.
func TestHeartbeatFailuresForATTLDropTheLease(t *testing.T) {
	h, _, _ := start(t, false)
	require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
	for range 10000 {
		h.fakeReg.Server.FailNext("HeartbeatCluster", codes.Unavailable)
	}
	for range 40 {
		h.fakeReg.Server.FailNext("RegisterCluster", codes.Unavailable)
	}
	h.lease.Kick()
	require.Eventually(t, func() bool {
		return !h.lease.Registered() && mcstest.MetricValue(t, h.reg, "dynamo_mcs_controller_cluster_registered", nil) == 0
	}, 5*time.Second, 5*time.Millisecond)
	require.Eventually(t, func() bool { return len(h.registrations()) >= 2 }, 10*time.Second, 10*time.Millisecond)
	assert.Equal(t, []bool{true, false}, h.registrations()[:2])
}

// A second cluster started with the same cluster id is refused while the
// first holds the lease: it reports the conflict and never takes the lease,
// so the first cluster's lease and exports are untouched.
func TestDuplicateClusterIDIsRefused(t *testing.T) {
	h, _, _ := start(t, false)
	require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
	epoch := h.lease.Epoch()

	id := mcstest.Identity()
	id.InstanceID = "another-cluster"
	other := lease.New(lease.Options{
		Registry: h.fakeReg.Client,
		Identity: id,
		TTL:      300 * time.Millisecond,
		Logger:   testr.New(t),
		Backoff:  client.Backoff{Initial: 10 * time.Millisecond, Max: 50 * time.Millisecond, Multiplier: 2},
	})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- other.Start(ctx) }()
	t.Cleanup(func() {
		cancel()
		assert.NoError(t, <-done)
	})
	require.Eventually(t, other.ClusterIDInUse, 5*time.Second, 10*time.Millisecond)
	assert.False(t, other.Registered())
	time.Sleep(500 * time.Millisecond)
	assert.True(t, other.ClusterIDInUse())
	assert.Equal(t, epoch, h.lease.Epoch(), "the first cluster keeps its lease")
	assert.Equal(t, []bool{true}, h.registrations(), "and never registers again")
	c, err := h.cluster(t)
	require.NoError(t, err)
	assert.Equal(t, mcstest.Identity().InstanceID, c.GetInstanceId())
	assert.True(t, h.lease.Registered())
}

func TestRegistrationRetries(t *testing.T) {
	srv := mcstest.StartRegistry(t)
	for range 4 {
		srv.Server.FailNext("RegisterCluster", codes.Internal)
	}
	l := lease.New(lease.Options{Registry: srv.Client, Identity: mcstest.Identity(), Logger: testr.New(t),
		Backoff: client.Backoff{Initial: 5 * time.Millisecond, Max: 20 * time.Millisecond}})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- l.Start(ctx) }()
	require.NoError(t, l.WaitRegistered(mcstest.Ctx(t)))
	assert.Equal(t, 5, srv.Server.CallCount("RegisterCluster"))
	cancel()
	require.NoError(t, <-done)
	assert.False(t, l.Registered())

	waitCtx, waitCancel := context.WithCancel(context.Background())
	waitCancel()
	assert.ErrorIs(t, l.WaitRegistered(waitCtx), context.Canceled)
}

func TestDeregisterOnShutdown(t *testing.T) {
	for _, deregister := range []bool{false, true} {
		h, cancel, done := start(t, deregister)
		require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
		cancel()
		require.NoError(t, <-done)
		done <- nil // for the cleanup
		_, err := h.cluster(t)
		if deregister {
			assert.Equal(t, codes.NotFound, status.Code(err))
		} else {
			assert.NoError(t, err)
		}
	}
}

func TestDeregisterFailureIsLogged(t *testing.T) {
	h, cancel, done := start(t, true)
	require.NoError(t, h.lease.WaitRegistered(mcstest.Ctx(t)))
	h.fakeReg.Server.FailNext("DeregisterCluster", codes.Internal)
	cancel()
	require.NoError(t, <-done)
	done <- nil
	_, err := h.cluster(t)
	assert.NoError(t, err, "the lease expires instead")
}

// serve serves srv on another listener whose unary calls first pass through
// hook, with the full method name, and returns a client of it.
func serve(t *testing.T, srv *fakeregistry.Server, hook func(method string) error) *client.Client {
	t.Helper()
	gs := grpc.NewServer(append(srv.ServerOptions(), grpc.ChainUnaryInterceptor(
		func(ctx context.Context, req any, info *grpc.UnaryServerInfo, handler grpc.UnaryHandler) (any, error) {
			if err := hook(info.FullMethod); err != nil {
				return nil, err
			}
			return handler(ctx, req)
		}))...)
	srv.Register(gs)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(gs.Stop)
	return mcstest.NewClient(t, "http://"+lis.Addr().String())
}

func run(t *testing.T, l *lease.Lease) context.CancelFunc {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- l.Start(ctx) }()
	var once sync.Once
	stop := func() {
		once.Do(func() {
			cancel()
			assert.NoError(t, <-done)
		})
	}
	t.Cleanup(stop)
	return stop
}

// A heartbeat that answers just after the local TTL renews the lease without
// a registration; it must still release WaitRegistered, or the Resyncer,
// which waits there before every resync, stops for good.
func TestLateHeartbeatReleasesWaitRegistered(t *testing.T) {
	const ttl = 900 * time.Millisecond
	srv := fakeregistry.New()
	var (
		slow   atomic.Bool
		lastOK atomic.Int64
	)
	c := serve(t, srv, func(method string) error {
		now := time.Now()
		switch {
		case strings.HasSuffix(method, "/RegisterCluster"):
			lastOK.Store(now.UnixNano())
		case strings.HasSuffix(method, "/HeartbeatCluster"):
			if !slow.Load() {
				lastOK.Store(now.UnixNano())
				return nil
			}
			expiry := time.Unix(0, lastOK.Load()).Add(ttl)
			if now.Before(expiry.Add(-150 * time.Millisecond)) {
				return status.Error(codes.Internal, "slow registry")
			}
			// Answer 80 ms after the local TTL, within the TTL/3 deadline.
			time.Sleep(time.Until(expiry.Add(80 * time.Millisecond)))
			slow.Store(false)
		}
		return nil
	})
	m := metrics.New()
	var regs atomic.Int32
	l := lease.New(lease.Options{
		Registry: c, Identity: mcstest.Identity(), TTL: ttl, Metrics: m, Logger: testr.New(t),
		OnRegistered: func(bool) { regs.Add(1) },
		Backoff:      client.Backoff{Initial: 10 * time.Millisecond, Max: 50 * time.Millisecond, Multiplier: 2},
	})
	run(t, l)
	require.NoError(t, l.WaitRegistered(mcstest.Ctx(t)))
	slow.Store(true)
	l.Kick()

	require.Eventually(t, func() bool { return !l.Registered() }, 3*time.Second, time.Millisecond,
		"the lease runs out locally while the late heartbeat is in flight")
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	require.NoError(t, l.WaitRegistered(ctx), "the late heartbeat renews the lease and releases the waiter")
	assert.True(t, l.Registered())
	assert.Equal(t, int32(1), regs.Load(), "renewed by the heartbeat, not by a registration")
}

// The TTL can run out while the loop sleeps after a failed heartbeat; the
// next iteration then registers, and cluster_registered must drop to 0 while
// those registrations fail.
func TestGaugeDropsWhenTheTTLRunsOutBetweenHeartbeats(t *testing.T) {
	const ttl = 600 * time.Millisecond
	fake := mcstest.StartRegistry(t)
	reg := prometheus.NewRegistry()
	m := metrics.New()
	require.NoError(t, m.Register(reg))
	// Failed heartbeats wait min(backoff, TTL/3), here TTL/3 exactly, so the
	// third failure sleeps across the TTL.
	l := lease.New(lease.Options{
		Registry: fake.Client, Identity: mcstest.Identity(), TTL: ttl, Metrics: m, Logger: testr.New(t),
		Backoff: client.Backoff{Initial: time.Minute, Max: time.Minute},
	})
	run(t, l)
	require.NoError(t, l.WaitRegistered(mcstest.Ctx(t)))
	for range 100 {
		fake.Server.FailNext("HeartbeatCluster", codes.Internal)
		fake.Server.FailNext("RegisterCluster", codes.Internal)
	}
	l.Kick()
	require.Eventually(t, func() bool { return fake.Server.CallCount("RegisterCluster") >= 2 }, 5*time.Second, 5*time.Millisecond)
	assert.False(t, l.Registered())
	assert.Equal(t, 0.0, mcstest.MetricValue(t, reg, "dynamo_mcs_controller_cluster_registered", nil))
}

// A controller whose lease expired, and whose cluster id another instance
// has registered since, is refused with CLUSTER_ID_IN_USE. Stopping it with
// DeregisterOnShutdown must leave the other instance's registration and
// exports alone.
func TestRefusedControllerDoesNotDeregisterTheHolder(t *testing.T) {
	const ttl = 600 * time.Millisecond
	var clock atomic.Int64
	clock.Store(time.Now().UnixNano())
	srv := fakeregistry.New(fakeregistry.WithClock(func() time.Time { return time.Unix(0, clock.Load()) }))
	var partitioned atomic.Bool
	a := serve(t, srv, func(method string) error {
		if partitioned.Load() && strings.Contains(method, "ClusterService") {
			return status.Error(codes.Unavailable, "partitioned")
		}
		return nil
	})
	b := serve(t, srv, func(string) error { return nil })

	la := lease.New(lease.Options{
		Registry: a, Identity: mcstest.Identity(), TTL: ttl, DeregisterOnShutdown: true, Logger: testr.New(t),
		Backoff: client.Backoff{Initial: 10 * time.Millisecond, Max: 50 * time.Millisecond, Multiplier: 2},
	})
	stopA := run(t, la)
	require.NoError(t, la.WaitRegistered(mcstest.Ctx(t)))

	partitioned.Store(true)
	require.Eventually(t, func() bool { return !la.Registered() }, 5*time.Second, 5*time.Millisecond)
	// The registry raises a short TTL to its minimum; an hour passes any.
	clock.Add(int64(time.Hour))
	srv.Refresh()

	id := mcstest.Identity()
	id.InstanceID = "another-cluster"
	_, err := b.Clusters().Register(mcstest.Ctx(t), &mcsv1.RegisterClusterRequest{
		Clusterset: id.ClusterSet, Cluster: id.Cluster, Region: id.Region, InstanceId: id.InstanceID,
		LeaseTtl: durationpb.New(time.Minute),
	})
	require.NoError(t, err)
	srv.PutExport(mcstest.ClusterSet, mcstest.Cluster, "default", "web", fakeregistry.ServiceSpec(), nil)

	partitioned.Store(false)
	require.Eventually(t, la.ClusterIDInUse, 5*time.Second, 5*time.Millisecond)
	stopA()

	got, err := b.Clusters().Get(mcstest.Ctx(t), &mcsv1.GetClusterRequest{Clusterset: mcstest.ClusterSet, Cluster: mcstest.Cluster})
	require.NoError(t, err, "the holder stays registered")
	assert.Equal(t, "another-cluster", got.GetCluster().GetInstanceId())
	exports, err := b.ServiceExports().List(mcstest.Ctx(t), &mcsv1.ListServiceExportsRequest{Clusterset: mcstest.ClusterSet, Cluster: mcstest.Cluster})
	require.NoError(t, err)
	assert.Len(t, exports.GetExports(), 1, "and keeps its exports")
}

// The registry expires a lease by its own clock, which can run ahead of the
// controller's. A controller that still counts its lease as live then
// deregisters at shutdown, and the registry refuses it for the instance that
// took the cluster id.
func TestRegistryRefusesTheDeregisterOfAnotherInstance(t *testing.T) {
	var clock atomic.Int64
	clock.Store(time.Now().UnixNano())
	srv := fakeregistry.New(fakeregistry.WithClock(func() time.Time { return time.Unix(0, clock.Load()) }))
	var partitioned atomic.Bool
	a := serve(t, srv, func(method string) error {
		if partitioned.Load() && strings.HasSuffix(method, "/HeartbeatCluster") {
			return status.Error(codes.Unavailable, "partitioned")
		}
		return nil
	})
	b := serve(t, srv, func(string) error { return nil })

	la := lease.New(lease.Options{
		Registry: a, Identity: mcstest.Identity(), TTL: time.Minute, DeregisterOnShutdown: true, Logger: testr.New(t),
	})
	stopA := run(t, la)
	require.NoError(t, la.WaitRegistered(mcstest.Ctx(t)))
	partitioned.Store(true)
	clock.Add(int64(time.Hour))
	srv.Refresh()

	id := mcstest.Identity()
	id.InstanceID = "another-cluster"
	_, err := b.Clusters().Register(mcstest.Ctx(t), &mcsv1.RegisterClusterRequest{
		Clusterset: id.ClusterSet, Cluster: id.Cluster, Region: id.Region, InstanceId: id.InstanceID,
	})
	require.NoError(t, err)
	srv.PutExport(mcstest.ClusterSet, mcstest.Cluster, "default", "web", fakeregistry.ServiceSpec(), nil)
	require.True(t, la.Registered(), "the controller still counts its lease as live")
	stopA()

	got, err := b.Clusters().Get(mcstest.Ctx(t), &mcsv1.GetClusterRequest{Clusterset: mcstest.ClusterSet, Cluster: mcstest.Cluster})
	require.NoError(t, err, "the holder stays registered")
	assert.Equal(t, "another-cluster", got.GetCluster().GetInstanceId())
	exports, err := b.ServiceExports().List(mcstest.Ctx(t), &mcsv1.ListServiceExportsRequest{Clusterset: mcstest.ClusterSet, Cluster: mcstest.Cluster})
	require.NoError(t, err)
	assert.Len(t, exports.GetExports(), 1, "and keeps its exports")
}
