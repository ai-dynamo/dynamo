// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package fakeregistry is an in-process registry for tests.
//
// It serves mcs-registry's own gRPC handlers, materialized view and watch hub
// over the in-memory store, so client, controller and integration tests get
// the registry's validation, defaults, merged ServiceImports with conflict
// conditions, lease and generation semantics, error details and watch
// revisions, without a store or a server process. TestMatchesRegistry checks
// that a request sequence gets identical answers from both.
//
// What differs is the plumbing around the handlers:
//
//   - One replica; writes are visible to reads and watches at once.
//   - The clock is settable (WithClock). Leases are evaluated by a refresh
//     loop (WithRefreshInterval, 1 s by default; 0 disables it); call
//     Refresh after moving the clock to expire leases deterministically.
//   - WithBookmarkInterval(0) turns bookmarks off; WithHistory and
//     WithWatchQueue size resume history and watcher queues.
//   - No authentication.
//
// Fault injection: FailNext and FailNextWith make the next call of a method
// fail, CloseWatches ends every open watch, SetServing(false) makes the
// health service report NOT_SERVING, SetServerInfo overrides GetServerInfo,
// and Stop on a Running listener drops its connections. CallCount and
// WatcherCount let tests observe traffic.
//
// Usage:
//
//	srv := fakeregistry.New()
//	run := srv.ServeBufconn()          // or srv.ServeLocal() on 127.0.0.1:0
//	defer run.Stop()
//	conn, _ := grpc.NewClient("passthrough:///fakeregistry",
//		grpc.WithContextDialer(run.Dialer()),
//		grpc.WithTransportCredentials(insecure.NewCredentials()))
//
// Seeding helpers (EnsureCluster, PutExport, SetEndpoints, DeleteExport,
// RemoveCluster) call the same handlers in-process and panic if the registry
// rejects the request. ServiceSpec, TCPPort, ReadyEndpoints, WithHostnames and
// WithPodNames build typical export specs and endpoints.
package fakeregistry
