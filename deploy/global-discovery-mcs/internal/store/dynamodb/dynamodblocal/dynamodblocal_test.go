// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package dynamodblocal

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestWaitForDynamoDBRetriesUntilReady(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Amz-Target") != "DynamoDB_20120810.ListTables" ||
			!strings.Contains(r.Header.Get("Authorization"), "Credential=local/") {
			http.Error(w, "expected signed ListTables", http.StatusBadRequest)
			return
		}
		if calls.Add(1) == 1 {
			http.Error(w, "not ready", http.StatusServiceUnavailable)
			return
		}
		_, _ = fmt.Fprint(w, `{"TableNames":[]}`)
	}))
	defer server.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	require.NoError(t, waitForDynamoDB(ctx, server.URL))
	require.EqualValues(t, 2, calls.Load())
}

func TestWaitForDynamoDBReportsLastProbeError(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	probeDone := make(chan struct{})
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if calls.Add(1) == 2 {
			cancel()
			<-probeDone
			return
		}
		w.Header().Set("Content-Type", "application/x-amz-json-1.0")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = fmt.Fprint(w, `{"__type":"ServiceUnavailable","message":"still starting"}`)
	}))
	defer server.Close()
	defer close(probeDone)

	err := waitForDynamoDB(ctx, server.URL)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorContains(t, err, "still starting")
}

func TestReadLogTail(t *testing.T) {
	const limit = 4 * 1024
	for _, input := range []string{"short", strings.Repeat("a", limit) + strings.Repeat("b", 2*limit) + "end"} {
		tail, err := readLogTail(strings.NewReader(input))
		require.NoError(t, err)
		require.Equal(t, input[max(0, len(input)-limit):], tail)
	}
}
