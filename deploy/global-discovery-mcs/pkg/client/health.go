// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package client

import (
	"context"
	"net"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/resolver"
)

// unhealthyAddr is a resolved registry address (one replica behind a URL)
// that answered UNAVAILABLE, reported NOT_SERVING or let a watch go idle.
// The resolver leaves it out of the list it pushes to pick_first until the
// backoff expires, so the client moves to the next address instead of
// staying on a replica that is up but not serving.
type unhealthyAddr struct {
	// failures counts the consecutive failures; it grows the backoff and
	// is reset by a successful call after the backoff.
	failures int
	until    time.Time
}

// unhealthyFor returns how long the n-th consecutive failure (0 for the
// first) sets an address aside: the client's Backoff delay, but at least
// ConnectTimeout, so that the mark outlasts the move to another endpoint
// and a resolution during the move cannot bring pick_first back.
func (c *Client) unhealthyFor(n int) time.Duration {
	return max(c.cfg.Backoff.Delay(n), c.cfg.ConnectTimeout)
}

// observeEndpoint records the outcome of a call answered by the endpoint at
// addr: UNAVAILABLE sets the address aside, OK clears its failure count.
// Calls that never reached an endpoint (no peer) are ignored; gRPC is
// already reconnecting. DEADLINE_EXCEEDED is ignored too: a slow but live
// registry keeps its traffic, and keepalive closes a silent transport.
func (c *Client) observeEndpoint(addr net.Addr, code codes.Code) {
	ua, ok := addr.(*urlAddr)
	if !ok || ua.addr == "" {
		return
	}
	switch code {
	case codes.OK:
		c.markAvailable(ua.addr)
	case codes.Unavailable:
		c.markUnavailable(ua.addr, "answered UNAVAILABLE")
	}
}

// markUnavailable sets addr aside for unhealthyFor its consecutive failures
// and has the resolver push the addresses again without it, which makes
// pick_first drop a connection to addr when another address is available.
// When none is and the client is connected to addr, the resolver makes
// pick_first connect again. When the connection moves, the WatchLoops move
// too.
func (c *Client) markUnavailable(addr, why string) {
	now := time.Now()
	c.mu.Lock()
	u := c.unhealthy[addr]
	if u == nil {
		u = &unhealthyAddr{}
		c.unhealthy[addr] = u
	}
	u.until = now.Add(c.unhealthyFor(u.failures))
	u.failures++
	r, until := c.res, u.until
	c.mu.Unlock()
	url, hostport := decodeAddr(addr)
	c.logger.Warn("registry endpoint "+why+"; skipping it in the failover order",
		"url", url, "address", hostport, "for", until.Sub(now))
	if r == nil || c.currentAddr() != addr {
		if r != nil {
			r.refilter()
		}
		return
	}
	if !r.refilter() {
		r.reconnect()
	}
	c.restartWatches()
}

// markAvailable clears the failure count of addr after a successful call,
// so that a later failure starts the backoff from the beginning again. A
// backoff in progress is kept: pick_first stays where it is.
func (c *Client) markAvailable(addr string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if u := c.unhealthy[addr]; u != nil && u.failures != 0 && !time.Now().Before(u.until) {
		delete(c.unhealthy, addr)
	}
}

// available returns addrs without those within their backoff.
func (c *Client) available(addrs []resolver.Address) []resolver.Address {
	now := time.Now()
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.unhealthy) == 0 {
		return addrs
	}
	healthy := make([]resolver.Address, 0, len(addrs))
	for _, a := range addrs {
		if u := c.unhealthy[a.Addr]; u != nil && now.Before(u.until) {
			continue
		}
		healthy = append(healthy, a)
	}
	return healthy
}

// healthyAddresses returns addrs without those within their backoff. When
// that would leave none, every address is kept: a replica that answered
// UNAVAILABLE is still better than no replica.
func (c *Client) healthyAddresses(addrs []resolver.Address) []resolver.Address {
	if healthy := c.available(addrs); len(healthy) > 0 {
		return healthy
	}
	return addrs
}

// isHealthMethod reports whether fullMethod belongs to the gRPC health
// service, which the interceptors leave alone.
func isHealthMethod(fullMethod string) bool {
	return strings.HasPrefix(fullMethod, "/"+healthpb.Health_ServiceDesc.ServiceName+"/")
}

// healthLoop watches the gRPC health service of the replica the client is
// connected to (grpc.health.v1.Health/Watch) and sets its address aside
// while it reports NOT_SERVING, as the registry does while its view is
// stale, its store is unreachable or it is shutting down. Its calls then
// time out or fail without UNAVAILABLE, so the client could not tell
// otherwise.
func (c *Client) healthLoop() {
	defer c.wg.Done()
	for attempt := 0; ; attempt++ {
		if c.watchHealth(c.ctx) {
			attempt = 0
		}
		select {
		case <-c.ctx.Done():
			return
		case <-time.After(c.cfg.Backoff.Delay(attempt)):
		}
	}
}

// watchHealth runs one health watch until it fails, its replica reports
// NOT_SERVING or the client moves to another endpoint. It reports whether
// the replica reported SERVING.
func (c *Client) watchHealth(ctx context.Context) bool {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	restart := c.watchRestarted()
	go func() {
		select {
		case <-restart:
			cancel()
		case <-ctx.Done():
		}
	}()
	stream, err := healthpb.NewHealthClient(c.conn).Watch(ctx, &healthpb.HealthCheckRequest{}, grpc.WaitForReady(true))
	if err != nil {
		return false
	}
	serving := false
	for {
		resp, err := stream.Recv()
		if err != nil {
			return serving
		}
		if resp.GetStatus() == healthpb.HealthCheckResponse_SERVING {
			serving = true
			continue
		}
		if p, ok := peer.FromContext(stream.Context()); ok {
			if ua, ok := p.Addr.(*urlAddr); ok && ua.addr != "" {
				c.markUnavailable(ua.addr, "reports "+resp.GetStatus().String())
			}
		}
		return serving
	}
}
