/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package frontendadmission

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestHTTPProberMapsTheFrontendStatusToAnAnswer(t *testing.T) {
	tests := []struct {
		name      string
		status    int
		want      Answer
		wantError string
	}{
		{name: "204 means admitted", status: http.StatusNoContent, want: Admitted},
		{name: "503 means not admitted yet", status: http.StatusServiceUnavailable, want: NotAdmitted},
		{name: "404 means the frontend has no admission route", status: http.StatusNotFound, want: Unsupported},
		{name: "another status is not a usable answer", status: http.StatusInternalServerError, want: Unreachable, wantError: "unexpected status 500"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Log("Start a frontend that answers the admission route with the status under test")
			var gotMethod, gotPath string
			frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotMethod, gotPath = r.Method, r.URL.Path
				w.WriteHeader(test.status)
			}))
			defer frontend.Close()

			t.Log("Probe the frontend for one worker instance")
			answer, err := NewHTTPProber().Probe(context.Background(), strings.TrimPrefix(frontend.URL, "http://"), 7587889441921245)

			t.Log("Check the request and the answer")
			assert.Equal(t, http.MethodGet, gotMethod)
			assert.Equal(t, "/v1/workers/7587889441921245/admitted", gotPath)
			assert.Equal(t, test.want, answer)
			if test.wantError == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, test.wantError)
			}
		})
	}
}

func TestHTTPProberReportsAFrontendThatDoesNotAnswer(t *testing.T) {
	t.Log("Take the address of a frontend and stop it")
	frontend := httptest.NewServer(http.NotFoundHandler())
	address := strings.TrimPrefix(frontend.URL, "http://")
	frontend.Close()

	t.Log("Probe the stopped frontend")
	answer, err := NewHTTPProber().Probe(context.Background(), address, 7)

	t.Log("Check that the failure is reported with its cause")
	assert.Equal(t, Unreachable, answer)
	require.Error(t, err)
}
