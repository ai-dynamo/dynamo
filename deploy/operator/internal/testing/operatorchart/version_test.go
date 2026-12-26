/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package operatorchart

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestAppVersion(t *testing.T) {
	cases := []struct {
		name       string
		appVersion string
		want       string
		wantError  string
	}{
		{name: "operator version differs from chart version", appVersion: `appVersion: "1.7.0"`, want: "1.7.0"},
		{name: "prerelease is preserved", appVersion: `appVersion: "1.8.0-rc.1"`, want: "1.8.0-rc.1"},
		{name: "missing application version", wantError: "invalid appVersion"},
		{name: "invalid application version", appVersion: `appVersion: "unknown"`, wantError: "invalid appVersion"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Log("Create a chart with a package version independent of the operator version")
			directory := t.TempDir()
			chart := "apiVersion: v2\nname: dynamo-operator\nversion: 9.0.0\n" + tc.appVersion + "\n"
			require.NoError(t, os.WriteFile(filepath.Join(directory, "Chart.yaml"), []byte(chart), 0o600))
			t.Setenv("OPERATOR_CHART_DIR", directory)

			t.Log("Read the application version and reject missing or invalid values without a fallback")
			version, err := AppVersion()
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				require.Empty(t, version)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, version)
		})
	}
}
