// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package client

import (
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/resolver"
	"google.golang.org/grpc/status"

	mcsv1 "github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/api/gen/go/dynamo/mcs/v1"
)

// TestFailbackRequiresServing fails the client over to the secondary, brings
// the primary back reachable but NOT_SERVING, and expects the client to stay
// on the secondary until the primary reports SERVING.
func TestFailbackRequiresServing(t *testing.T) {
	primary := startFake(t, "primary")
	secondary := startFake(t, "secondary")
	dns := newFakeResolver(map[string]string{"primary.registry.test": "127.0.0.1", "secondary.registry.test": "127.0.0.1"})
	c := newTestClient(t, Config{
		URLs:                 []string{primary.url("primary.registry.test"), secondary.url("secondary.registry.test")},
		Resolver:             dns,
		PrimaryRetryInterval: 50 * time.Millisecond,
	})
	primaryURL, secondaryURL := primary.canonical("primary.registry.test"), secondary.canonical("secondary.registry.test")
	require.Equal(t, "primary", region(t, c))

	primary.srv.SetServing(false)
	primary.stop()
	require.Eventually(t, func() bool {
		info, err := c.ServerInfo().Get(testCtx(t))
		return err == nil && info.GetRegion() == "secondary"
	}, 10*time.Second, 20*time.Millisecond)
	assert.Equal(t, secondaryURL, c.CurrentURL())

	// Reachable again, but its health service answers NOT_SERVING: the
	// probe fails and the client stays where it is.
	primary.restart(t)
	assert.Never(t, func() bool { return c.CurrentURL() == primaryURL }, 500*time.Millisecond, 20*time.Millisecond,
		"no return to a primary that reports NOT_SERVING")
	assert.False(t, c.returnToPrimary(testCtx(t)))
	assert.Equal(t, "secondary", region(t, c))

	primary.srv.SetServing(true)
	require.Eventually(t, func() bool { return c.CurrentURL() == primaryURL }, 10*time.Second, 20*time.Millisecond)
	assert.Equal(t, "primary", region(t, c))
}

// TestUnavailableSkipsEndpoint has the connected primary answer a call with
// UNAVAILABLE and expects the client to move to the secondary although the
// primary is reachable, then to return once the backoff has expired.
func TestUnavailableSkipsEndpoint(t *testing.T) {
	primary := startFake(t, "primary")
	secondary := startFake(t, "secondary")
	dns := newFakeResolver(map[string]string{"primary.registry.test": "127.0.0.1", "secondary.registry.test": "127.0.0.1"})
	reg := prometheus.NewRegistry()
	c := newTestClient(t, Config{
		URLs:                 []string{primary.url("primary.registry.test"), secondary.url("secondary.registry.test")},
		Resolver:             dns,
		PrimaryRetryInterval: -1,
		MaxAttempts:          1,
		Registerer:           reg,
	})
	primaryURL, secondaryURL := primary.canonical("primary.registry.test"), secondary.canonical("secondary.registry.test")
	require.Equal(t, "primary", region(t, c))
	req := &mcsv1.ListServiceImportsRequest{Clusterset: testClusterset}

	primary.srv.FailNext("ListServiceImports", codes.Unavailable)
	_, err := c.ServiceImports().List(testCtx(t), req)
	require.Equal(t, codes.Unavailable, status.Code(err))
	assert.True(t, markedURL(c, primaryURL))

	require.Eventually(t, func() bool { return c.CurrentURL() == secondaryURL }, 10*time.Second, 20*time.Millisecond,
		"the client leaves a reachable endpoint that answered UNAVAILABLE")
	assert.Equal(t, "secondary", region(t, c))
	v, _ := metricValue(t, reg, MetricEndpointFailoversTotal, nil)
	assert.Equal(t, 1.0, v)
	// The mark lasts at least ConnectTimeout (1 s here) and no probe runs
	// before it expires; then the primary serves, so a probe moves the
	// client back.
	assert.False(t, c.returnToPrimary(testCtx(t)), "the primary is skipped while marked")
	require.Eventually(t, func() bool { return !markedURL(c, primaryURL) }, 5*time.Second, 5*time.Millisecond)
	require.Eventually(t, func() bool { return c.returnToPrimary(testCtx(t)) }, 5*time.Second, 20*time.Millisecond)
	require.Eventually(t, func() bool { return c.CurrentURL() == primaryURL }, 10*time.Second, 20*time.Millisecond)
	assert.Equal(t, "primary", region(t, c))
	require.Eventually(t, func() bool { return !markedURL(c, primaryURL) }, time.Second, 5*time.Millisecond)
}

// TestUnavailableDoesNotWaitForLookups holds a resolution in a slow lookup
// and expects marking the connected endpoint UNAVAILABLE to return at once
// and the client to move to the secondary while the lookup is still held.
func TestUnavailableDoesNotWaitForLookups(t *testing.T) {
	primary := startFake(t, "primary")
	secondary := startFake(t, "secondary")
	dns := newFakeResolver(map[string]string{"primary.registry.test": "127.0.0.1", "secondary.registry.test": "127.0.0.1"})
	c := newTestClient(t, Config{
		URLs:                 []string{primary.url("primary.registry.test"), secondary.url("secondary.registry.test")},
		Resolver:             dns,
		PrimaryRetryInterval: -1,
		ConnectTimeout:       5 * time.Second,
	})
	primaryURL, secondaryURL := primary.canonical("primary.registry.test"), secondary.canonical("secondary.registry.test")
	require.Equal(t, "primary", region(t, c))

	entered, release := dns.block("secondary.registry.test")
	t.Cleanup(release)
	c.mu.Lock()
	r := c.res
	c.mu.Unlock()
	require.NotNil(t, r)
	r.ResolveNow(resolver.ResolveNowOptions{})
	select {
	case <-entered:
	case <-time.After(5 * time.Second):
		t.Fatal("no resolution started")
	}

	addr := c.currentAddr()
	require.Equal(t, primaryURL, urlOf(addr))
	done := make(chan struct{})
	go func() {
		c.markUnavailable(addr, "failed in the test")
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("markUnavailable waited for the held lookup")
	}
	require.Eventually(t, func() bool { return c.CurrentURL() == secondaryURL }, 3*time.Second, 20*time.Millisecond,
		"the client moves before the held lookup ends")
	release()
	assert.Equal(t, "secondary", region(t, c))
}

// TestHealthyAddresses checks the address filter and the backoff growth of
// the endpoint health bookkeeping without a connection.
func TestHealthyAddresses(t *testing.T) {
	c := &Client{
		cfg:       Config{Backoff: Backoff{Initial: 50 * time.Millisecond, Max: 200 * time.Millisecond, Multiplier: 2, Jitter: 0}},
		logger:    quietLogger,
		unhealthy: map[string]*unhealthyAddr{},
	}
	a := resolver.Address{Addr: encodeAddr("http://a:80", "10.0.0.1:80")}
	b := resolver.Address{Addr: encodeAddr("http://b:80", "10.0.0.2:80")}
	all := []resolver.Address{a, b}
	peerA, peerB := &urlAddr{url: "http://a:80", addr: a.Addr}, &urlAddr{url: "http://b:80", addr: b.Addr}

	assert.Equal(t, all, c.healthyAddresses(all), "nothing marked")
	c.observeEndpoint(peerA, codes.Internal)
	assert.Equal(t, all, c.healthyAddresses(all), "only UNAVAILABLE marks")
	c.observeEndpoint(nil, codes.Unavailable)
	assert.Equal(t, all, c.healthyAddresses(all), "no peer, no mark")

	c.observeEndpoint(peerA, codes.Unavailable)
	assert.True(t, markedURL(c, "http://a:80"))
	assert.Equal(t, []resolver.Address{b}, c.healthyAddresses(all))
	first := c.unhealthy[a.Addr].until

	c.observeEndpoint(peerB, codes.Unavailable)
	assert.Equal(t, all, c.healthyAddresses(all), "every address unhealthy: all are kept")

	// A success within the backoff keeps the mark; the next failure grows it.
	c.observeEndpoint(peerA, codes.OK)
	assert.True(t, markedURL(c, "http://a:80"))
	c.observeEndpoint(peerA, codes.Unavailable)
	assert.Equal(t, 2, c.unhealthy[a.Addr].failures)
	assert.Greater(t, c.unhealthy[a.Addr].until.Sub(first), 40*time.Millisecond, "the second failure backs off longer")

	// Expired marks do not filter, and a success after expiry clears them.
	c.unhealthy[a.Addr].until = time.Now().Add(-time.Millisecond)
	c.unhealthy[b.Addr].until = time.Now().Add(-time.Millisecond)
	assert.False(t, markedURL(c, "http://a:80"))
	assert.Equal(t, all, c.healthyAddresses(all))
	c.observeEndpoint(peerA, codes.OK)
	assert.NotContains(t, c.unhealthy, a.Addr)
	assert.Contains(t, c.unhealthy, b.Addr)
}

// urlOf returns the URL of a resolver address.
func urlOf(addr string) string {
	url, _ := decodeAddr(addr)
	return url
}

// markedURL reports whether an address of url is within its backoff.
func markedURL(c *Client, url string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for addr, u := range c.unhealthy {
		if urlOf(addr) == url && time.Now().Before(u.until) {
			return true
		}
	}
	return false
}
