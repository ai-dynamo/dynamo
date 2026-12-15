// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package events

import (
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/bsm/gomega"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
)

type recordingRecorder struct {
	regarding runtime.Object
	related   runtime.Object
	eventType string
	reason    string
	action    string
	note      string
	calls     int
}

func (r *recordingRecorder) Eventf(regarding, related runtime.Object, eventType, reason, action, format string, args ...any) {
	r.regarding, r.related = regarding, related
	r.eventType, r.reason, r.action = eventType, reason, action
	r.note = fmt.Sprintf(format, args...)
	r.calls++
}

func TestRecorderFormatsAndCapsNotes(t *testing.T) {
	tests := []struct {
		name       string
		format     string
		diagnostic string
		want       string
	}{
		{
			name:       "short diagnostic keeps percent signs and UTF-8",
			format:     "failure: %s",
			diagnostic: "100% €",
			want:       "failure: 100% €",
		},
		{
			name:       "formatted prefix counts toward the multibyte limit",
			format:     "failure: %s",
			diagnostic: "100% " + strings.Repeat("€", 700),
			want:       "failure: 100% " + strings.Repeat("€", 336),
		},
		{
			name:       "ASCII uses the entire byte limit",
			format:     "%s",
			diagnostic: strings.Repeat("x", 2000),
			want:       strings.Repeat("x", maxNoteBytes),
		},
		{
			name:       "a note at the limit stays unchanged",
			format:     "%s",
			diagnostic: strings.Repeat("x", maxNoteBytes),
			want:       strings.Repeat("x", maxNoteBytes),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := gomega.NewGomegaWithT(t)
			t.Log("Record a formatted diagnostic with both Event objects and metadata")
			regarding := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: "parent", Namespace: "default"}}
			related := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "worker", Namespace: "default"}}
			delegate := &recordingRecorder{}
			recorder := NewRecorder(delegate)
			recorder.Eventf(regarding, related, corev1.EventTypeWarning, "CreateFailed", "Create", tt.format, tt.diagnostic)

			t.Log("The delegate receives the bounded note and unchanged Event metadata")
			g.Expect(delegate.calls).To(gomega.Equal(1))
			g.Expect(delegate.regarding).To(gomega.BeIdenticalTo(regarding))
			g.Expect(delegate.related).To(gomega.BeIdenticalTo(related))
			g.Expect(delegate.eventType).To(gomega.Equal(corev1.EventTypeWarning))
			g.Expect(delegate.reason).To(gomega.Equal("CreateFailed"))
			g.Expect(delegate.action).To(gomega.Equal("Create"))
			g.Expect(delegate.note).To(gomega.Equal(tt.want))
			g.Expect(len(delegate.note)).To(gomega.BeNumerically("<=", maxNoteBytes))
			g.Expect(utf8.ValidString(delegate.note)).To(gomega.BeTrue())
			g.Expect(strings.HasPrefix(fmt.Sprintf(tt.format, tt.diagnostic), delegate.note)).To(gomega.BeTrue())
		})
	}
}
