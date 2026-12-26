// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package client

import (
	"strconv"

	"google.golang.org/genproto/googleapis/rpc/errdetails"
	"google.golang.org/grpc/status"

	"github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs/api"
)

// errorInfo returns the registry ErrorInfo detail of err, or nil.
func errorInfo(err error) *errdetails.ErrorInfo {
	st, ok := status.FromError(err)
	if !ok {
		return nil
	}
	for _, d := range st.Details() {
		if info, ok := d.(*errdetails.ErrorInfo); ok && info.GetDomain() == api.ErrorDomain {
			return info
		}
	}
	return nil
}

// Reason returns the registry error reason of err (one of the api.Reason*
// constants), or "" when err carries none.
func Reason(err error) string {
	return errorInfo(err).GetReason()
}

// StaleGeneration reports whether err is a STALE_GENERATION error that
// carries the stored generation, and returns it. Retry with a generation
// above it, for example with Generation.Observe then Generation.Next. It
// returns false when the stored generation is missing or not a decimal
// number, since a retry could not be ordered after it.
func StaleGeneration(err error) (current uint64, ok bool) {
	info := errorInfo(err)
	if info.GetReason() != api.ReasonStaleGeneration {
		return 0, false
	}
	current, perr := strconv.ParseUint(info.GetMetadata()[api.MetadataCurrentGeneration], 10, 64)
	if perr != nil {
		return 0, false
	}
	return current, true
}

// IsLeaseEpochMismatch reports whether a heartbeat failed because its epoch
// is not current. The writer registers again and resends its state.
func IsLeaseEpochMismatch(err error) bool {
	return Reason(err) == api.ReasonLeaseEpochMismatch
}

// IsClusterIDInUse reports whether a registration was refused because
// another cluster instance holds an active lease on the cluster id.
func IsClusterIDInUse(err error) bool {
	return Reason(err) == api.ReasonClusterIDInUse
}

// IsClusterNotRegistered reports whether a call failed because the cluster
// has no registration.
func IsClusterNotRegistered(err error) bool {
	return Reason(err) == api.ReasonClusterNotRegistered
}
