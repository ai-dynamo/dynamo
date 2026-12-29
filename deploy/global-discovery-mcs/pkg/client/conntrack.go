// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package client

import (
	"context"
	"net"
	"sync/atomic"

	"google.golang.org/grpc/stats"
)

// urlAddr is the remote address of a connection made by the client's
// dialer. It carries the registry URL and the resolver address the
// connection was made to, so the stats handler and the endpoint health can
// attribute it.
type urlAddr struct {
	net.Addr
	url string
	// addr is the resolver address, url|host:port.
	addr string
}

// trackedConn reports a urlAddr as its remote address.
type trackedConn struct {
	net.Conn
	remote net.Addr
}

func (c *trackedConn) RemoteAddr() net.Addr { return c.remote }

// dial dials an address produced by the resolver.
func (c *Client) dial(ctx context.Context, addr string) (net.Conn, error) {
	url, hostport := decodeAddr(addr)
	var conn net.Conn
	var err error
	if c.cfg.Dialer != nil {
		conn, err = c.cfg.Dialer(ctx, hostport)
	} else {
		var d net.Dialer
		conn, err = d.DialContext(ctx, "tcp", hostport)
	}
	if err != nil {
		return nil, err
	}
	return &trackedConn{Conn: conn, remote: &urlAddr{Addr: conn.RemoteAddr(), url: url, addr: addr}}, nil
}

// connInfo identifies one transport of the client's ClientConn.
type connInfo struct {
	id     uint64
	url    string
	addr   string
	remote net.Addr
	// used is set once the transport carried a call. pick_first can race
	// several connection attempts; only the one it keeps carries calls.
	used bool
}

type connKey struct{}

// connTracker is a stats.Handler that follows the transports of the
// client's ClientConn: which URL the client is connected to, failovers and
// reconnect hooks.
type connTracker struct {
	c   *Client
	seq atomic.Uint64
}

func (t *connTracker) TagRPC(ctx context.Context, _ *stats.RPCTagInfo) context.Context { return ctx }

func (t *connTracker) HandleRPC(_ context.Context, s stats.RPCStats) {
	if h, ok := s.(*stats.OutHeader); ok && h.Client {
		t.c.carried(h.RemoteAddr)
	}
}

func (t *connTracker) TagConn(ctx context.Context, info *stats.ConnTagInfo) context.Context {
	a, ok := info.RemoteAddr.(*urlAddr)
	if !ok || a.url == "" {
		return ctx
	}
	return context.WithValue(ctx, connKey{}, &connInfo{id: t.seq.Add(1), url: a.url, addr: a.addr, remote: a})
}

func (t *connTracker) HandleConn(ctx context.Context, s stats.ConnStats) {
	ci, _ := ctx.Value(connKey{}).(*connInfo)
	if ci == nil {
		return
	}
	switch s.(type) {
	case *stats.ConnBegin:
		t.c.connBegin(ci)
	case *stats.ConnEnd:
		t.c.connEnd(ci)
	}
}

// connBegin records a live transport. It does not become the current one
// until it carries a call.
func (c *Client) connBegin(ci *connInfo) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.conns[ci.remote] = ci
}

// carried makes the transport to remote the current one. The first call on
// a transport after the client's first one runs the OnReconnect hooks; one
// to another URL than the previous counts as a failover.
func (c *Client) carried(remote net.Addr) {
	c.mu.Lock()
	ci := c.conns[remote]
	if ci == nil || (ci.used && c.current == ci) {
		c.mu.Unlock()
		return
	}
	c.current = ci
	c.setConnectedLocked()
	if ci.used {
		c.mu.Unlock()
		return
	}
	ci.used = true
	first := !c.everConnected
	prev := c.lastURL
	c.everConnected = true
	c.lastURL = ci.url
	if !first {
		c.pendingReconnect = ci.url
	}
	c.mu.Unlock()

	switch {
	case first:
		c.logger.Info("connected to the registry", "url", ci.url)
	case prev != ci.url:
		c.metrics.failovers.Inc()
		c.logger.Warn("registry endpoint changed", "from", prev, "to", ci.url)
	default:
		c.logger.Info("reconnected to the registry", "url", ci.url)
	}
	if !first {
		signal(c.reconnectCh)
	}
	signal(c.serverInfoCh)
}

// connEnd forgets a transport. When it was the current one, another live
// transport that carried calls, if any, becomes current.
func (c *Client) connEnd(ci *connInfo) {
	c.mu.Lock()
	defer c.mu.Unlock()
	delete(c.conns, ci.remote)
	if c.current != ci {
		return
	}
	c.current = nil
	for _, o := range c.conns {
		if o.used && (c.current == nil || o.id > c.current.id) {
			c.current = o
		}
	}
	c.setConnectedLocked()
}

// setConnectedLocked sets the connected gauge to 1 for the current URL and
// 0 for the others.
func (c *Client) setConnectedLocked() {
	for _, u := range c.knownURLsLocked() {
		c.metrics.connected.WithLabelValues(u).Set(0)
	}
	if c.current != nil {
		c.metrics.connected.WithLabelValues(c.current.url).Set(1)
	}
}

// currentAddr returns the resolver address of the current transport, or "".
func (c *Client) currentAddr() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.current == nil {
		return ""
	}
	return c.current.addr
}

// signal does a non-blocking send on a channel of capacity one.
func signal(ch chan struct{}) {
	select {
	case ch <- struct{}{}:
	default:
	}
}
