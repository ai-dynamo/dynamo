/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLoadInputSchema(t *testing.T) {
	t.Log("Compile the schema the admission webhook embeds on startup.")
	_, err := LoadInputSchema()
	require.NoError(t, err)
}

func TestCompileSchemaPatternUnicodeEscapes(t *testing.T) {
	t.Log("Match JSON Schema Unicode whitespace and preserve a literal backslash.")
	pattern, err := compileSchemaPattern(`^[\u00a0\u2003]+\\u00a0$`)
	require.NoError(t, err)
	require.True(t, pattern.MatchString("\u00a0\u2003"+`\u00a0`))
	require.False(t, pattern.MatchString(" "+`\u00a0`))
}
