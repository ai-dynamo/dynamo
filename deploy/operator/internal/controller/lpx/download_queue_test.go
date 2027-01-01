// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package lpx

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

func TestSharedDownload(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		recorder := events.NewFakeRecorder(10)
		q := newDownloadQueue(recorder)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go q.Start(ctx)
		first, second := newModelDownloadDGD(modelDownloadTestBuildID), newModelDownloadDGD(modelDownloadTestBuildID)
		first.Name, second.Name = "first", "second"
		calls := 0
		run := func(context.Context) (bool, error) { calls++; return false, errors.New("unavailable") }
		ready, err := q.ensure(first, modelDownloadTestBuildID, run)
		require.NoError(t, err)
		require.False(t, ready)
		q.ensure(second, modelDownloadTestBuildID, run)
		synctest.Wait()
		require.Contains(t, <-recorder.Events, "Warning ModelDownloadFailed")
		require.Contains(t, <-recorder.Events, "unavailable")
		q.releaseExcept(client.ObjectKeyFromObject(first), nil)
		time.Sleep(time.Minute)
		synctest.Wait()
		require.Equal(t, 3, calls)
		require.Len(t, recorder.Events, 2)
		q.releaseExcept(client.ObjectKeyFromObject(second), nil)
		_, err = q.ensure(first, modelDownloadTestBuildID, run)
		require.ErrorIs(t, err, errDownloadExhausted)
		synctest.Wait()
		require.Equal(t, 3, calls)
	})
}
