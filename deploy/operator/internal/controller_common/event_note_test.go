/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package controller_common

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/bsm/gomega"
)

func TestTruncateKeepsWholeCharacters(t *testing.T) {
	g := gomega.NewGomegaWithT(t)
	g.Expect(TruncateUTF8("short", 10)).To(gomega.Equal("short"))
	g.Expect(TruncateUTF8("ab€cd", 4)).To(gomega.Equal("ab"))
	g.Expect(TruncateUTF8("ab€cd", 5)).To(gomega.Equal("ab€"))
	g.Expect(TruncateUTF8(strings.Repeat("x", 2000), MaxEventNoteBytes)).To(gomega.HaveLen(MaxEventNoteBytes))

	// 1024 is not a multiple of 3, so the cut falls inside a "€".
	long := strings.Repeat("€", 700)
	note := EventNote(long)
	g.Expect(len(note)).To(gomega.BeNumerically("<=", MaxEventNoteBytes))
	g.Expect(utf8.ValidString(note)).To(gomega.BeTrue())
	g.Expect(strings.HasPrefix(long, note)).To(gomega.BeTrue())
	g.Expect(note).To(gomega.HaveLen(1023))
}
