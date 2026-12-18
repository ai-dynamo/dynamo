// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package client

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/grpc/resolver"
)

// minResolveInterval spaces re-resolutions requested by gRPC, which asks
// after every failed connection attempt.
var minResolveInterval = time.Second

// addrSep separates the URL from host:port in a resolver address. The
// prefix makes every address an "unknown family" to pick_first, which then
// keeps the URL order instead of interleaving IPv4 and IPv6, and lets the
// dialer attribute each connection to its URL.
const addrSep = "|"

func encodeAddr(url, hostport string) string { return url + addrSep + hostport }

func decodeAddr(addr string) (url, hostport string) {
	before, after, ok := strings.CutLast(addr, addrSep)
	if !ok {
		return "", addr
	}
	return before, after
}

// lookup resolves the host of t with the configured Resolver. An IP literal
// resolves to itself.
func (c *Client) lookup(ctx context.Context, t target) ([]string, error) {
	if ip, err := netip.ParseAddr(t.host); err == nil {
		return []string{ip.String()}, nil
	}
	ctx, cancel := context.WithTimeout(ctx, c.cfg.ConnectTimeout)
	defer cancel()
	ips, err := c.cfg.Resolver.LookupHost(ctx, t.host)
	if err != nil {
		return nil, err
	}
	if len(ips) == 0 {
		return nil, fmt.Errorf("no addresses for %s", t.host)
	}
	return ips, nil
}

// addresses resolves targets in order into resolver addresses. A target
// whose lookup fails keeps the addresses of its last successful lookup, so
// a DNS error never removes a URL that still answers; one that never
// resolved is skipped. It fails only when no target has addresses.
func (c *Client) addresses(ctx context.Context, targets []target) ([]resolver.Address, error) {
	var addrs []resolver.Address
	var errs []error
	for _, t := range targets {
		ips, err := c.lookup(ctx, t)
		c.mu.Lock()
		if err == nil {
			c.lastIPs[t.url] = ips
		} else {
			ips = c.lastIPs[t.url]
		}
		c.mu.Unlock()
		if err != nil {
			errs = append(errs, fmt.Errorf("resolve %s: %w", t.url, err))
		}
		for _, ip := range ips {
			addrs = append(addrs, resolver.Address{
				Addr:       encodeAddr(t.url, net.JoinHostPort(ip, t.port)),
				ServerName: t.serverName,
			})
		}
	}
	if len(addrs) == 0 {
		return nil, fmt.Errorf("mcs client: no registry URL resolved: %w", errors.Join(errs...))
	}
	if len(errs) > 0 {
		c.logger.Debug("some registry URLs did not resolve; keeping their last addresses", "error", errors.Join(errs...))
	}
	return addrs, nil
}

// resolverBuilder builds the per-client resolver. Its scheme is unique per
// Client, and it is passed with grpc.WithResolvers, so clients never share
// resolver state.
type resolverBuilder struct {
	c *Client
}

func (b *resolverBuilder) Scheme() string { return b.c.resolverScheme }

func (b *resolverBuilder) Build(_ resolver.Target, cc resolver.ClientConn, _ resolver.BuildOptions) (resolver.Resolver, error) {
	ctx, cancel := context.WithCancel(b.c.ctx)
	r := &registryResolver{c: b.c, cc: cc, ctx: ctx, cancel: cancel, trigger: make(chan struct{}, 1)}
	b.c.setResolver(r)
	b.c.wg.Add(1)
	go r.run()
	return r, nil
}

// registryResolver resolves every configured URL, then the fallbacks advertised
// by GetServerInfo, in order on start and on every ResolveNow, and pushes
// the addresses to pick_first without those of the URLs within their
// UNAVAILABLE backoff (see markUnavailable).
type registryResolver struct {
	c       *Client
	cc      resolver.ClientConn
	ctx     context.Context
	cancel  context.CancelFunc
	trigger chan struct{}

	// resolveMu serialises resolutions, which can each wait for a lookup
	// per target, so that an older result never replaces a newer one.
	resolveMu sync.Mutex
	// mu serialises state pushes. It is never held during a lookup:
	// refilter runs on the paths of callers that got UNAVAILABLE.
	mu sync.Mutex
	// resolved is every address of the last successful resolution and
	// pushed the subset last given to pick_first.
	resolved []resolver.Address
	pushed   []resolver.Address
	// reconnects counts reconnect calls; see tagLocked.
	reconnects int
}

func (r *registryResolver) ResolveNow(resolver.ResolveNowOptions) {
	select {
	case r.trigger <- struct{}{}:
	default:
	}
}

func (r *registryResolver) Close() {
	r.cancel()
	r.c.clearResolver(r)
}

// run resolves on start and on every ResolveNow, and retries a failed
// resolution with the client's Backoff until one succeeds: with no
// address, gRPC has no connection whose failure would ask again.
func (r *registryResolver) run() {
	defer r.c.wg.Done()
	var last time.Time
	failures := 0
	for {
		if wait := minResolveInterval - time.Since(last); !last.IsZero() && wait > 0 {
			select {
			case <-r.ctx.Done():
				return
			case <-time.After(wait):
			}
		}
		last = time.Now()
		var retry <-chan time.Time
		if r.resolve(false) {
			failures = 0
		} else {
			retry = time.After(r.c.cfg.Backoff.Delay(failures))
			failures++
		}
		select {
		case <-r.ctx.Done():
			return
		case <-r.trigger:
		case <-retry:
		}
	}
}

// resolve re-resolves every target and pushes the healthy addresses when
// they changed, or always with force. It reports whether any target had
// addresses.
func (r *registryResolver) resolve(force bool) bool {
	r.resolveMu.Lock()
	defer r.resolveMu.Unlock()
	addrs, err := r.c.addresses(r.ctx, r.c.allTargets())
	if r.ctx.Err() != nil {
		return true
	}
	if err != nil {
		r.c.logger.Warn("registry name resolution failed; retrying", "error", err)
		r.cc.ReportError(err)
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.ctx.Err() != nil {
		return true
	}
	r.resolved = addrs
	r.pushLocked(force)
	return true
}

// refilter pushes the last resolved addresses again with the current
// endpoint health, without resolving. markUnavailable calls it so that
// pick_first leaves an endpoint at once rather than after the next spaced
// resolution. It reports whether the pushed list changed.
func (r *registryResolver) refilter() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.ctx.Err() != nil || r.resolved == nil {
		return false
	}
	return r.pushLocked(false)
}

// reconnectKey is the address attribute that holds the reconnect count.
type reconnectKey struct{}

// reconnect pushes the same addresses as new ones, which makes pick_first
// drop its connection and connect again. markUnavailable calls it when the
// connected address is set aside but no other is available: behind one
// virtual IP, only a new connection reaches another replica.
func (r *registryResolver) reconnect() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.ctx.Err() != nil || r.resolved == nil {
		return
	}
	r.reconnects++
	r.pushLocked(true)
}

// tagLocked returns addrs carrying the reconnect count, which pick_first
// compares like the rest of the address.
func (r *registryResolver) tagLocked(addrs []resolver.Address) []resolver.Address {
	if r.reconnects == 0 {
		return addrs
	}
	tagged := make([]resolver.Address, len(addrs))
	for i, a := range addrs {
		a.Attributes = a.Attributes.WithValue(reconnectKey{}, r.reconnects)
		tagged[i] = a
	}
	return tagged
}

// pushLocked pushes the healthy subset of the resolved addresses when it
// differs from the last push, or always with force. It reports whether it
// pushed.
func (r *registryResolver) pushLocked(force bool) bool {
	addrs := r.tagLocked(r.c.healthyAddresses(r.resolved))
	if !force && slices.EqualFunc(addrs, r.pushed, func(a, b resolver.Address) bool { return a.Equal(b) }) {
		return false
	}
	r.pushed = addrs
	if err := r.cc.UpdateState(resolver.State{Addresses: addrs}); err != nil {
		r.c.logger.Debug("registry resolver state rejected", "error", err)
	}
	return true
}

// returnTo pushes only the given addresses, which makes pick_first drop its
// current connection and connect to them, then the full list again, which
// keeps the new connection.
func (r *registryResolver) returnTo(addrs []resolver.Address) {
	r.mu.Lock()
	if r.ctx.Err() != nil {
		r.mu.Unlock()
		return
	}
	_ = r.cc.UpdateState(resolver.State{Addresses: r.tagLocked(addrs)})
	r.pushed = nil
	r.mu.Unlock()
	r.resolve(true)
}
