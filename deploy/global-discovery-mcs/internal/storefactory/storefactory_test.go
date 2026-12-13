// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package storefactory

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/config"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/store"
	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/internal/store/memory"
)

func TestOpen(t *testing.T) {
	cfg := config.Default()
	st, err := Open(context.Background(), cfg)
	require.NoError(t, err)
	assert.IsType(t, &memory.Store{}, st)

	// The DynamoDB opener builds a client without touching the network, but
	// it needs a region.
	cfg.Store = config.StoreDynamoDB
	cfg.Region = ""
	isolateAWSConfig(t)
	_, err = Open(context.Background(), cfg)
	assert.ErrorContains(t, err, "no AWS region")
	cfg.Region = "us-east-1"
	cfg.DynamoDBEndpoint = "http://127.0.0.1:1"
	st, err = Open(context.Background(), cfg)
	require.NoError(t, err)
	require.NoError(t, st.Close())

	cfg.Store = "etcd"
	_, err = Open(context.Background(), cfg)
	assert.ErrorContains(t, err, "unknown store")

	Register("test", func(context.Context, *config.Config) (store.Store, error) { return memory.New(), nil })
	t.Cleanup(func() {
		mu.Lock()
		delete(openers, "test")
		mu.Unlock()
	})
	assert.Equal(t, []string{"dynamodb", "memory", "test"}, Kinds())
	cfg.Store = "test"
	_, err = Open(context.Background(), cfg)
	require.NoError(t, err)
}

// isolateAWSConfig hides every source the AWS SDK reads a region from, so a
// developer's profile or shared config cannot satisfy the missing region.
func isolateAWSConfig(t *testing.T) {
	t.Helper()
	dir := t.TempDir()
	for k, v := range map[string]string{
		"AWS_REGION":                  "",
		"AWS_DEFAULT_REGION":          "",
		"AWS_PROFILE":                 "",
		"AWS_DEFAULT_PROFILE":         "",
		"AWS_CONFIG_FILE":             filepath.Join(dir, "config"),
		"AWS_SHARED_CREDENTIALS_FILE": filepath.Join(dir, "credentials"),
		"AWS_EC2_METADATA_DISABLED":   "true",
	} {
		t.Setenv(k, v)
	}
}
