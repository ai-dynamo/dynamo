/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Package frontendadmission asks frontend Pods whether they have admitted a worker.
package frontendadmission

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"time"
)

const (
	// RequestTimeout bounds one admission probe.
	RequestTimeout = 3 * time.Second
	// MaxConcurrentProbes bounds the probes that run at once for one worker Pod.
	MaxConcurrentProbes = 10
)

// Answer is what one frontend said about one worker instance.
type Answer int

const (
	// Admitted means that the frontend has completed admission of the worker.
	Admitted Answer = iota
	// NotAdmitted means that the frontend has not completed admission of the worker yet.
	NotAdmitted
	// Unsupported means that the frontend does not serve the admission route.
	Unsupported
	// Unreachable means that the frontend did not give a usable answer.
	Unreachable
)

// Prober asks one frontend whether it has admitted one worker instance.
type Prober interface {
	// Probe asks the frontend at address, a host:port pair. It returns Unreachable with the
	// cause when the frontend gives no usable answer.
	Probe(ctx context.Context, address string, instanceID uint64) (Answer, error)
}

// HTTPProber asks a frontend over plain HTTP.
type HTTPProber struct {
	httpClient *http.Client
}

// NewHTTPProber returns a prober whose requests time out after RequestTimeout.
func NewHTTPProber() *HTTPProber {
	return &HTTPProber{
		httpClient: &http.Client{
			Timeout: RequestTimeout,
			CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}
}

// Probe sends GET /v1/workers/{instanceID}/admitted to the frontend at address.
func (p *HTTPProber) Probe(ctx context.Context, address string, instanceID uint64) (Answer, error) {
	url := fmt.Sprintf("http://%s/v1/workers/%d/admitted", address, instanceID)
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return Unreachable, fmt.Errorf("build admission probe: %w", err)
	}

	response, err := p.httpClient.Do(request)
	if err != nil {
		return Unreachable, err
	}
	defer func() { _ = response.Body.Close() }()

	// The route answers with an empty body. Drain a bounded amount so the connection is reused.
	_, _ = io.Copy(io.Discard, io.LimitReader(response.Body, 4096))

	switch response.StatusCode {
	case http.StatusNoContent:
		return Admitted, nil
	case http.StatusServiceUnavailable:
		return NotAdmitted, nil
	case http.StatusNotFound:
		return Unsupported, nil
	default:
		return Unreachable, fmt.Errorf("unexpected status %d", response.StatusCode)
	}
}
