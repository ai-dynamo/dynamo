// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package events caps Kubernetes Event notes at the recorder boundary.
package events

import (
	"fmt"
	"unicode/utf8"

	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/events"
)

const maxNoteBytes = 1024

type recorder struct {
	delegate events.EventRecorder
}

// NewRecorder wraps a non-nil recorder so formatted notes fit the API server's limit.
func NewRecorder(delegate events.EventRecorder) events.EventRecorder {
	return &recorder{delegate: delegate}
}

func (r *recorder) Eventf(regarding, related runtime.Object, eventType, reason, action, format string, args ...any) {
	note := truncateNote(fmt.Sprintf(format, args...))
	r.delegate.Eventf(regarding, related, eventType, reason, action, "%s", note)
}

// truncateNote keeps whole characters when the byte limit cuts through UTF-8.
func truncateNote(note string) string {
	if len(note) <= maxNoteBytes {
		return note
	}
	end := maxNoteBytes
	for end > 0 && !utf8.RuneStart(note[end]) {
		end--
	}
	return note[:end]
}
