// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package client

import (
	"context"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/resolver"
	"google.golang.org/grpc/status"

	mcsv1 "github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/api/gen/go/dynamo/mcs/v1"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/pkg/fakeregistry"
)

// leaseTTL is the registry's lease TTL plus its skew allowance: a writer
// must reach a serving replica within it.
const leaseTTL = 32 * time.Second

// blackhole makes connections to one address silent once enabled: writes
// are discarded, reads deliver nothing and new dials hang until their
// deadline, as with a powered-off node or a dropped route.
type blackhole struct {
	addr string
	on   atomic.Bool
}

func (b *blackhole) dial(ctx context.Context, hostport string) (net.Conn, error) {
	if hostport == b.addr && b.on.Load() {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	var d net.Dialer
	conn, err := d.DialContext(ctx, "tcp", hostport)
	if err != nil || hostport != b.addr {
		return conn, err
	}
	return &silentConn{Conn: conn, b: b}, nil
}

type silentConn struct {
	net.Conn
	b *blackhole
}

func (c *silentConn) Write(p []byte) (int, error) {
	if c.b.on.Load() {
		return len(p), nil
	}
	return c.Conn.Write(p)
}

func (c *silentConn) Read(p []byte) (int, error) {
	for {
		n, err := c.Conn.Read(p)
		if err != nil || !c.b.on.Load() {
			return n, err
		}
	}
}

// epochOf returns the view epoch of a revision.
func epochOf(revision string) string {
	epoch, _, _ := strings.Cut(revision, ":")
	return epoch
}

// TestBlackholedPrimaryFailsOver silences the primary without closing its
// connection and expects the default keepalive to move calls and watches
// to the secondary within one lease TTL.
func TestBlackholedPrimaryFailsOver(t *testing.T) {
	if testing.Short() {
		t.Skip("waits for the default keepalive")
	}
	a := startFake(t, "a", fakeregistry.WithBookmarkInterval(100*time.Millisecond))
	b := startFake(t, "b", fakeregistry.WithBookmarkInterval(100*time.Millisecond))
	hole := &blackhole{addr: a.addr}
	dns := newFakeResolver(map[string]string{"a.test": "127.0.0.1", "b.test": "127.0.0.1"})
	c := newTestClient(t, Config{
		URLs:       []string{a.url("a.test"), b.url("b.test")},
		Resolver:   dns,
		Dialer:     hole.dial,
		RPCTimeout: 300 * time.Millisecond,
	})
	require.Equal(t, "a", region(t, c))
	loop := NewWatchLoop(c, WatchLoopConfig[*mcsv1.ServiceImport]{
		Name:  WatchServiceImports,
		Watch: c.ServiceImports().Watcher(&mcsv1.WatchServiceImportsRequest{Clusterset: testClusterset}),
	})
	runLoop(t, loop)
	require.Eventually(t, func() bool { return epochOf(loop.Revision()) == a.srv.ViewEpoch() }, 5*time.Second, 10*time.Millisecond)

	hole.on.Store(true)
	start := time.Now()
	require.Eventually(t, func() bool {
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		defer cancel()
		info, err := c.ServerInfo().Get(ctx)
		return err == nil && info.GetRegion() == "b"
	}, leaseTTL, 100*time.Millisecond, "calls reach the secondary")
	require.Eventually(t, func() bool { return epochOf(loop.Revision()) == b.srv.ViewEpoch() }, leaseTTL-time.Since(start), 10*time.Millisecond,
		"the watch reaches the secondary")
}

// TestSilentWatchMovesToSecondary has the primary answer unary calls while
// its watch stays silent, and expects a WatchLoop IdleTimeout to move the
// client and the watch to the secondary.
func TestSilentWatchMovesToSecondary(t *testing.T) {
	a := startFake(t, "a", fakeregistry.WithBookmarkInterval(0))
	b := startFake(t, "b", fakeregistry.WithBookmarkInterval(50*time.Millisecond))
	dns := newFakeResolver(map[string]string{"a.test": "127.0.0.1", "b.test": "127.0.0.1"})
	c := newTestClient(t, Config{URLs: []string{a.url("a.test"), b.url("b.test")}, Resolver: dns, PrimaryRetryInterval: -1})
	require.Equal(t, "a", region(t, c))

	loop := NewWatchLoop(c, WatchLoopConfig[*mcsv1.ServiceImport]{
		Name:        WatchServiceImports,
		Watch:       c.ServiceImports().Watcher(&mcsv1.WatchServiceImportsRequest{Clusterset: testClusterset}),
		IdleTimeout: 300 * time.Millisecond,
	})
	runLoop(t, loop)
	require.Eventually(t, func() bool { return epochOf(loop.Revision()) == b.srv.ViewEpoch() }, 10*time.Second, 10*time.Millisecond,
		"the watch moves to the secondary")
	assert.Equal(t, b.canonical("b.test"), c.CurrentURL())
	assert.Equal(t, "b", region(t, c))
}

// withoutHealth registers every service but the gRPC health service, so a
// test can register its own.
type withoutHealth struct{ grpc.ServiceRegistrar }

func (r withoutHealth) RegisterService(sd *grpc.ServiceDesc, impl any) {
	if sd.ServiceName != healthpb.Health_ServiceDesc.ServiceName {
		r.ServiceRegistrar.RegisterService(sd, impl)
	}
}

// serveReplica serves srv on 127.0.0.1 with its own health server and an
// extra unary interceptor, as another replica sharing srv's state.
func serveReplica(t *testing.T, srv *fakeregistry.Server, hs *health.Server, intercept grpc.UnaryServerInterceptor) string {
	t.Helper()
	gs := grpc.NewServer(append(srv.ServerOptions(), grpc.ChainUnaryInterceptor(intercept))...)
	srv.Register(withoutHealth{gs})
	healthpb.RegisterHealthServer(gs, hs)
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	go func() { _ = gs.Serve(lis) }()
	t.Cleanup(gs.Stop)
	return lis.Addr().String()
}

// TestNotServingReplicaFailsOver has the primary replica hold every call
// until its deadline, as with a hung store, and report NOT_SERVING. The
// client must move to the secondary, whose heartbeats keep the lease
// active.
func TestNotServingReplicaFailsOver(t *testing.T) {
	srv := fakeregistry.New(fakeregistry.WithRegion("r"))
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_NOT_SERVING)
	hang := func(ctx context.Context, req any, info *grpc.UnaryServerInfo, handler grpc.UnaryHandler) (any, error) {
		if isHealthMethod(info.FullMethod) {
			return handler(ctx, req)
		}
		<-ctx.Done()
		return nil, status.FromContextError(ctx.Err()).Err()
	}
	primary := serveReplica(t, srv, hs, hang)
	secondary, err := srv.ServeLocal()
	require.NoError(t, err)
	t.Cleanup(secondary.Stop)
	_, pport, _ := net.SplitHostPort(primary)
	dns := newFakeResolver(map[string]string{"a.test": "127.0.0.1", "b.test": "127.0.0.1"})
	c := newTestClient(t, Config{
		URLs:                 []string{"http://a.test:" + pport, "http://b.test:" + secondary.URL()[strings.LastIndex(secondary.URL(), ":")+1:]},
		Resolver:             dns,
		PrimaryRetryInterval: 100 * time.Millisecond,
	})

	var epoch uint64
	require.Eventually(t, func() bool {
		ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
		defer cancel()
		resp, err := c.Clusters().Register(ctx, &mcsv1.RegisterClusterRequest{Clusterset: testClusterset, Cluster: "east", Region: "r"})
		epoch = resp.GetCluster().GetLease().GetEpoch()
		return err == nil
	}, leaseTTL, 100*time.Millisecond, "registration reaches the secondary")
	for range 5 {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		_, err := c.Clusters().Heartbeat(ctx, &mcsv1.HeartbeatClusterRequest{Clusterset: testClusterset, Cluster: "east", Epoch: epoch})
		cancel()
		require.NoError(t, err)
		time.Sleep(100 * time.Millisecond)
	}
	assert.Contains(t, c.CurrentURL(), "b.test", "no return to a primary that reports NOT_SERVING")
	resp, err := c.Clusters().Get(testCtx(t), &mcsv1.GetClusterRequest{Clusterset: testClusterset, Cluster: "east"})
	require.NoError(t, err)
	assert.Equal(t, mcsv1.LeaseState_LEASE_STATE_ACTIVE, resp.GetCluster().GetLease().GetState())
}

// TestInitialLookupFailureIsRetried starts with a URL whose name does not
// resolve yet and expects the client to connect once it does, without
// waiting for the PrimaryRetryInterval.
func TestInitialLookupFailureIsRetried(t *testing.T) {
	f := startFake(t, "a")
	dns := newFakeResolver(nil)
	c := newTestClient(t, Config{URLs: []string{f.url("registry.test")}, Resolver: dns})
	require.Eventually(t, func() bool { return dns.count("registry.test") >= 1 }, 5*time.Second, 5*time.Millisecond)
	dns.set("registry.test", "127.0.0.1")
	require.Eventually(t, func() bool {
		ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
		defer cancel()
		_, err := c.ServerInfo().Get(ctx)
		return err == nil
	}, 3*time.Second, 50*time.Millisecond)
}

// TestLookupFailureKeepsHealthyPrimary fails a lookup of the primary's
// name while the client is connected to it and expects the client to stay.
func TestLookupFailureKeepsHealthyPrimary(t *testing.T) {
	a := startFake(t, "a")
	b := startFake(t, "b")
	dns := newFakeResolver(map[string]string{"a.test": "127.0.0.1", "b.test": "127.0.0.1"})
	reg := prometheus.NewRegistry()
	c := newTestClient(t, Config{
		URLs:                 []string{a.url("a.test"), b.url("b.test")},
		Resolver:             dns,
		PrimaryRetryInterval: 50 * time.Millisecond,
		Registerer:           reg,
	})
	var hooks atomic.Int32
	c.OnReconnect(func(string) { hooks.Add(1) })
	require.Equal(t, "a", region(t, c))

	dns.set("a.test")
	before := dns.count("a.test")
	c.resolverInstance().ResolveNow(resolver.ResolveNowOptions{})
	require.Eventually(t, func() bool { return dns.count("a.test") > before }, 5*time.Second, 5*time.Millisecond)
	assert.Never(t, func() bool { return c.CurrentURL() != a.canonical("a.test") }, 500*time.Millisecond, 10*time.Millisecond)
	assert.Equal(t, "a", region(t, c))
	v, _ := metricValue(t, reg, MetricEndpointFailoversTotal, nil)
	assert.Zero(t, v)
	assert.Zero(t, hooks.Load())
}

// TestSingleURLLeavesUnavailableReplica resolves the only URL to two
// replicas, the first answering every call with UNAVAILABLE, and expects
// the client to move to the second.
func TestSingleURLLeavesUnavailableReplica(t *testing.T) {
	srv := fakeregistry.New(fakeregistry.WithRegion("r"))
	unavailable := func(ctx context.Context, req any, info *grpc.UnaryServerInfo, handler grpc.UnaryHandler) (any, error) {
		if isHealthMethod(info.FullMethod) {
			return handler(ctx, req)
		}
		return nil, status.Error(codes.Unavailable, "store unavailable")
	}
	hs := health.NewServer()
	bad := serveReplica(t, srv, hs, unavailable)
	good, err := srv.ServeLocal()
	require.NoError(t, err)
	t.Cleanup(good.Stop)
	replicas := map[string]string{"10.0.0.1:8080": bad, "10.0.0.2:8080": good.Addr()}
	dns := newFakeResolver(nil)
	dns.set("registry.test", "10.0.0.1", "10.0.0.2")
	c := newTestClient(t, Config{
		URLs:     []string{"http://registry.test:8080"},
		Resolver: dns,
		Dialer: func(ctx context.Context, hostport string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "tcp", replicas[hostport])
		},
	})
	var epoch uint64
	require.Eventually(t, func() bool {
		resp, err := c.Clusters().Register(testCtx(t), &mcsv1.RegisterClusterRequest{Clusterset: testClusterset, Cluster: "east", Region: "r"})
		epoch = resp.GetCluster().GetLease().GetEpoch()
		return err == nil
	}, 10*time.Second, 50*time.Millisecond)
	for range 3 {
		_, err := c.Clusters().Heartbeat(testCtx(t), &mcsv1.HeartbeatClusterRequest{Clusterset: testClusterset, Cluster: "east", Epoch: epoch})
		require.NoError(t, err)
	}
}

// delayedConn delays its first read, like a server whose preface is slow.
type delayedConn struct {
	net.Conn
	delay time.Duration
	once  sync.Once
}

func (c *delayedConn) Read(p []byte) (int, error) {
	c.once.Do(func() { time.Sleep(c.delay) })
	return c.Conn.Read(p)
}

// TestConcurrentConnectAttempts slows the primary down so that pick_first
// races a connection to the secondary, which wins, and expects the client
// to report the secondary, without a failover or a reconnect hook.
func TestConcurrentConnectAttempts(t *testing.T) {
	a := startFake(t, "a")
	b := startFake(t, "b")
	delays := map[string][2]time.Duration{a.addr: {450 * time.Millisecond, 500 * time.Millisecond}, b.addr: {100 * time.Millisecond, 250 * time.Millisecond}}
	dns := newFakeResolver(map[string]string{"a.test": "127.0.0.1", "b.test": "127.0.0.1"})
	reg := prometheus.NewRegistry()
	c := newTestClient(t, Config{
		URLs:                 []string{a.url("a.test"), b.url("b.test")},
		Resolver:             dns,
		PrimaryRetryInterval: -1,
		ConnectTimeout:       5 * time.Second,
		Registerer:           reg,
		Dialer: func(ctx context.Context, hostport string) (net.Conn, error) {
			d := delays[hostport]
			time.Sleep(d[0])
			var nd net.Dialer
			conn, err := nd.DialContext(ctx, "tcp", hostport)
			if err != nil {
				return nil, err
			}
			return &delayedConn{Conn: conn, delay: d[1]}, nil
		},
	})
	var hooks atomic.Int32
	c.OnReconnect(func(string) { hooks.Add(1) })
	require.Equal(t, "b", region(t, c))
	// Let the losing attempt finish and close.
	time.Sleep(time.Second)
	assert.Equal(t, b.canonical("b.test"), c.CurrentURL())
	v, _ := metricValue(t, reg, MetricConnected, map[string]string{"url": b.canonical("b.test")})
	assert.Equal(t, 1.0, v)
	v, _ = metricValue(t, reg, MetricEndpointFailoversTotal, nil)
	assert.Zero(t, v)
	assert.Zero(t, hooks.Load())
	assert.True(t, c.returnToPrimary(testCtx(t)), "failback starts from the connection in use")
}

// TestFallbackKeptWhenItDoesNotAdvertiseItself fails over to a fallback
// learned from the primary whose own GetServerInfo advertises nothing, and
// expects the client to stay on it.
func TestFallbackKeptWhenItDoesNotAdvertiseItself(t *testing.T) {
	a := startFake(t, "a")
	b := startFake(t, "b")
	fallback := b.canonical("127.0.0.1")
	a.srv.SetServerInfo(&mcsv1.GetServerInfoResponse{
		Region:    "a",
		Endpoints: []*mcsv1.ServerEndpoint{{Region: "b", GrpcUrl: fallback}},
	})
	dns := newFakeResolver(map[string]string{"a.test": "127.0.0.1"})
	c := newTestClient(t, Config{URLs: []string{a.url("a.test")}, Resolver: dns, PrimaryRetryInterval: -1})
	require.Equal(t, "a", region(t, c))
	require.Eventually(t, func() bool { return len(c.URLs()) == 2 }, 5*time.Second, 10*time.Millisecond)

	a.stop()
	require.Eventually(t, func() bool {
		info, err := c.ServerInfo().Get(testCtx(t))
		return err == nil && info.GetRegion() == "b"
	}, 10*time.Second, 20*time.Millisecond)
	for range 10 {
		assert.Equal(t, "b", region(t, c))
		time.Sleep(20 * time.Millisecond)
	}
	assert.Equal(t, []string{a.canonical("a.test"), fallback}, c.URLs())
}
