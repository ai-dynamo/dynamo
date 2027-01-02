<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scope

- Review against supported failure scenarios, including ownership errors, missing
  wakeups, unsafe deletion, and invalid API writes.
- Ask before changing documented trade-offs. Update these instructions when an
  intentional contract changes.
- Support DGD input edits and external scaling.
- Recovery from direct edits, force-deletion, or orphaning of managed
  resources are out of scope unless explicitly requested.
- Do not add migration or recovery machinery solely for unsupported cases.
- Minimize or exclude self-evident comments.

# Reconciliation

- Keep reconciliation linear: observe, derive desired state, apply changes, and
  return `ctrl.Result` and an error. Keep ordering and early returns visible.
- Pass native API objects and focused values directly. Avoid custom request or
  result bags, classification structs, and callback pipelines. Calculations and
  renderers may return values or native resources.
- Validate ownership and input freshness at the observation boundary, then trust
  those objects downstream. Document meaningful nil cases; do not repeat checks
  that callers have already established.
- Admission validates static user intent. Reconciliation validates the input
  handoff, observed resource structure, and compiler-dependent constraints.
  Placement, topology discovery, and GPU-shape calculation belong to the
  compiler/rendering and scheduler layers.
- Name functions after the resource or condition they handle. Prefer
  `pipelineRequest`, `schedulingFailed`, and `dgd` to ambiguous terms such as
  "attempt", "source", or "LPX deadline".

# Ownership and Identity

- The DynamoGraphDeployment (DGD) owns the LPXGraphDeployment (LPXGD). The LPXGD
  owns its PodCliqueSet (PCS) and Services. The PCS owns the
  LPUPipelineRequests (LPRs) and Grove hierarchy. Each independent workload has one
  PodCliqueScalingGroup (PCSG). A shared draft/target runtime remains one workload.
- LPRs have a controlling PCS owner reference with `blockOwnerDeletion: true`.
  Foreground PCS deletion keeps the owner present until blocking LPRs are gone.
  This is the supported lifecycle, not a guarantee against external orphaning.
- Admission prevents removing LPX components or changing them to non-LPX.
  Deleting the DGD removes its LPXGD through owner garbage collection.
  A missing/deleting DGD or incomplete input handoff stops publication; it does
  not authorize cleanup. A DGD UID mismatch is an error.
- Disabled integration leaves existing workloads intact and also stops the
  Cyborg fabric-pod placement: no pass removes a placement gate.
- Index LPRs by controlling PCS UID, validating the owner's API version and kind
  in the index. Do not add a PCS-name index or namespace-wide request scan.
- PCS identity derives from the LPXGD UID and stays stable across input edits.
  LPR names identify the LPXGD namespace, name, UID, workload, model, and PCSG
  ordinal.
- Keep identity and change detection separate: `InputRevision` synchronizes the
  parent-to-child handoff; workload digests detect immutable workload changes;
  `CompilerSnapshotDigestAnnotation` records compiler provenance and is part of
  immutable LPR intent. Neither input revision nor generation defines a batch.
- Accept restart completion only when the child's input revision matches the
  current DGD and the selected restart has reached the child. Check the persisted
  restart generation separately. The marker suffix retains delivery evidence
  across a legacy spec update. Install the LPX CRD before the operator so the
  API retains restart generations and scheduling failure evidence.

# Observation and Retries

- Read workload dependencies through the cached client and validate them once
  per reconciliation. On an identity Secret cache miss during download,
  read the Secret directly before comparing templates. This also handles
  delayed cache delivery when no download retries remain. Do not create the
  Secret during this check or repeat the read before a write.
- Before expansion or publication, check the live child UID, generation,
  deletion state and scheduling failure. This read protects against a cache
  entry that predates the failure. It is independent of the Secret fallback.
- Cyborg GPU resolution is a validation-only exception to dependency watches.
  Do not add ResourceClaim, ResourceClaimTemplate, or DeviceClass watches for it:
  the resolved count does not affect the rendered workload. Lookup failures use
  ordinary error retries, and DGD edits use the existing watch.
- Cyborg fabric-pod placement is the only reader of Nodes and the only cause
  of a Pod watch. The watch selects only the Pods of placed Cyborg PodCliques,
  and the placement reads Node metadata from the cache. Do not widen the Pod
  watch or add a complete Node cache. Agent cleanup reads one Pod by name.
- Do not add a Node watch or a Node event handler. A change of a Node label
  starts no pass. A placement reads the Node labels in its next pass, until
  each request of the workload replica is Bound or Degraded; a settled
  placement does not change. Before that, a label change can remove a fabric
  pod from the selection, and the pass then deletes its bound Pod as surplus.
  It is accepted that a label change during a placement can leave a Pod with a
  node selector that matches no Node, or a new fabric pod without a Pod until
  the next event of the workload.
- Observations are not an atomic snapshot. Publishing previously observed
  intent during a concurrent edit is accepted; watches drive convergence.
  UID/resource-version preconditions and write conflicts protect mutations.
- Use watches for cache visibility, publication, finalization, and input or
  scheduler changes. A watch-driven wait returns a zero result, not a polling
  interval. Keep progress gates explicit rather than treating a timer as a
  "stop this pass" signal.
- Reserve `RequeueAfter` for scheduling deadlines, bounded error retries while
  a deadline is active, and external download checks. The other deliberate use
  is the follow-up after recording `SchedulingFailed`, to start cleanup
  promptly. Child condition and component changes also wake reconciliation
  so that late observations cannot hide a correction. Ordinary errors use controller-runtime backoff.
- Synchronize the desired PCS before any replica write, including scale-down and
  deadline cleanup. After a PCS write, wait for its watched cache observation. Use
  the shared scaling predicate to defer Coherent replica writes until Grove's
  observed generation matches the current PCS generation and no rollout is active.
  Completed progress from an older generation does not acknowledge a new spec.
  Apply this generation wait only to Coherent: observed generation can lag
  throughout RollingRecreate without blocking its scaling. Initial Coherent
  configuration acknowledgement does not require scheduler requests or Ready pods.
  Continue observing readiness and component status while scaling is deferred.
  The Cyborg fabric-pod placement is the exception to the PCS order: it writes
  the capacity of its PodCliques from observed objects before the PCS write.
- After writing a PCS, wait for its watched observation before publishing LPRs.
  An LPR `AlreadyExists` response means wait for observation, not adopt an
  unverified object. Never adopt a foreign resource with the expected name.

# Publication

- Retain matching LPRs and their status across input edits. Collect missing
  requests in the same ordered pass that constructs desired requests. An
  immutable mismatch waits for its Grove engine to roll and LPX to release the
  old requests; incompatible layouts require PCS replacement.
- Before a PCS spec update, dry-run create each missing request, so the API
  server refuses an invalid request while the previous workload still runs.
  Only an `Invalid` response stops the pass; any other failure of the dry run,
  such as a full quota, does not. The dry run does not cover PCS replacement or
  validation that the scheduler performs after creation.
- Publish missing requests independently in workload/PCSG ordinal/model order.
  Partial publication and idempotent retries are supported; exactly-once
  batches are not required. Creation order does not guarantee scheduler order or prevent
  interior scheduling failures.
- Wait for terminating requests to disappear before reusing their names.
  Do not introduce batch finalizers or cleanup protocols.

# Capacity and Deletion

- Keep the top-level PCS replica count at one; workload capacity belongs to the
  PCSG. Correct top-level replica drift through normal synchronization, not
  PCS replacement.
- Seed the PCS's scaling-group template from immutable `MinAvailable` (default
  one), never from live or desired capacity. Apply explicit desired capacity
  through the PCSG `/scale` subresource before publishing requests. The seed stays
  positive and unchanged even when live capacity is zero.
- Explicit DGD replicas give this controller capacity ownership. Omitted
  replicas leave capacity externally managed: derive request ordinals from the
  observed PCSG and never change its capacity, including during deadline cleanup.
- External capacity is not persisted across PCS or PCSG replacement. A new
  group starts from the immutable template seed; its external scaler must
  reapply the desired count. Explicit DGD replicas are reapplied by this controller.
- Index PCSGs by controlling PCS, validating the owner's API version and kind
  in the index. Do not add a namespace-wide request scan.
- Cyborg fabric-pod placement owns the capacity of each Cyborg PodClique that
  has the placement label. The other Cyborg capacity rules, including external
  scaling, apply only to PodCliques without that label.
- Initial PCS creation needs no PCSG. Once the PCS exists, `Reconcile` waits
  until every configured group has an owned, non-deleting PCSG before proceeding.
  The PCSG watch resumes reconciliation. Downstream capacity, request, deadline,
  and readiness operations can rely on all configured groups being present.
  This also defers PCS updates and replacement until all groups are observed.
- Render a complete valid replacement before deleting an existing workload.
  A replacement error preserves the existing workload, even if its digest differs.
- For incompatible layouts, foreground-delete the PCS and recreate it after
  garbage collection. Grove rolls compatible layouts, including build changes.
- Admission rejects OnDelete for LPX DGDs: Grove would leave running Pods on
  stale templates, which the LPX scheduler treats as dependency loss. Do not
  add OnDelete-specific rollout handling.
- Grove makes PCS clique composition and scaling-group `CliqueNames` immutable.
  Model removal therefore requires PCS replacement. Do not trim group membership
  while retaining templates; those templates can become standalone cliques.
- For replica-only scale-in, lower PCSG capacity before deleting removed LPRs.
  Preserve the PCS and clique templates.
- For replica-only scale-out, wait for old request names to disappear, update
  capacity, then publish missing LPRs.
- Ordinary retirement waits for `status.committed` to clear after Grove cleanup.
  For build changes, all retiring requests in an engine must release before any
  are deleted. Keep UID/resource-version delete preconditions. Deadline cancellation
  remains separate.
- Ordinary retirement leaves Pod and PodClique cleanup to Grove and owner GC.
  The Dynamo operator's LPX controller may directly delete Pods only for an observed,
  owned, non-deleting NodeLocal LPR in `Releasing` for `requestChanged`,
  `dependencyChanged`, or `bindingFailed`: remove its journaled current and target
  Agent Pod UIDs, including plan-replacement predecessors, after verifying their
  PodClique -> PCSG -> PCS owner chain, including terminating PodCliques. Keep namespace
  checks and UID/resource-version delete preconditions. Retry missing observations
  without blocking cleanup of the remaining journaled Pods. Preserve Grove capacity
  and LPUPipelineRequest status, finalizers, and annotations.
- The only other direct Pod deletion is the removal of surplus Cyborg Pods by
  fabric-pod placement.
- Attempt release cleanup after DGD identity and input-handoff checks and owned
  Grove-resource observations, including every configured PCSG. It bypasses model
  downloads and desired workload resolution, not these earlier gates. Use observed
  LPRs even when they no longer match desired intent. Accepted tradeoff: before the
  desired PCS template is synchronized, Grove may recreate deleted Agents from the
  old template, requiring another release cycle.
- Cleanup errors do not stop downloads or workload reconciliation. Combine them
  with the final error before status persistence,
  retain the previous ObservedGeneration, and retry. Cap any later scheduled wakeup
  at the existing bounded error-retry interval; otherwise use ordinary error backoff.
- A terminating LPR is pending cleanup, not a reason to delete its PCS or Pods.
  Wait for scheduler finalization through watches, including when external
  capacity is unchanged.

# Cyborg Fabric-Pod Placement

- Derive the placement only from observed objects: the PodClique with the
  placement label, its template count in the observed PodCliqueSet, the
  observed LPRs and the Node labels. Do not read the DGD. Run after the DGD
  identity and input-handoff checks, and do not wait for a download or the
  desired workload. While the DGD is missing or its input revision is not
  delivered, no Pod is pinned: a replacement Pod stays behind its placement
  gate, and its fabric pod has no new bound Pod, until the handoff succeeds.
  The Pods of an observed PodClique have
  the placement gate of its template, and only the placement removes it.
- Set the placement label and the placement gate only on a Cyborg template
  whose Pods this controller pins. A gated Pod that no pass pins never runs.
  Place a PodClique only when it has the exact label value and the Cyborg role.
- Grove must copy the scheduling gates of a Pod template to its Pods
  (ai-dynamo/grove#1019). Do not add a substitute for a Grove that does not:
  report each unplaced Pod without the placement gate as an error, and do not
  pin it, label it or delete it. A pass with an error does not change the
  capacity.
- Remove the placement gate only in the write that sets the node selector, and
  only after Grove removed its own gate. Grove removes its gate with a list of
  the gates that stay, and Kubernetes refuses that write when a listed gate is
  gone.
- Do not change the Cyborg template when a placement changes. Grove rolls every
  Pod on a template change, and the LPX scheduler fences the template hash.
- Never change the rank or the replica index of a Pod, and never replace a Pod
  to change its Grove index. Cyborg reads its numbers only when its containers
  start, and the Pods that stay after a prune have Grove indexes above their
  count.
- A Pod keeps its position only while its rank is below the count and its
  replica index is congruent to its rank modulo the count. After a change of
  the count, each other Pod is surplus, and a new Pod takes the free numbers.
- The partition layout annotation is in the hashed PodClique template. The
  operator upgrade that added it rolls each placed workload one time, which was
  accepted because no placed workload existed. A later change of its value
  format rolls the placed workloads again, so it needs a documented migration.
- Report a refused plan even when a download is pending. Keep the refusal
  until the observed PodCliqueSet has the corrected build.
- The Pod list of the cache can be older than the request cache. After a full
  release and a new plan, two Pods of one rank can thus have one stage number
  until a pass observes the Pod with the earlier shape and removes it.
- Delete surplus Pods before a lower capacity, and write that capacity only in
  a pass that removes no Pod and finds the capacity of live Pods. If Grove
  observes the lower capacity first, it selects the Pods to remove by itself.
  Do not delete a Pod without a placement: Grove's scale-in removes it.
- Do not hold the position or the numbers of a Pod that has a deletion mark. A
  new Pod can take them while the old Pod stops.
- Write the capacity with the observed resource version of the PodClique. Grove
  can replace a PodClique with one of the same name that has no placement label.
  Return a conflict as an error: the PodClique watch drops some updates, so a
  new version does not always start a pass. Delete a surplus Pod with its
  observed UID and resource version.
- Delete surplus Pods before the pins. A surplus Pod runs with its rank and its
  replica index until it is gone. When a removal fails or has a conflict, pin
  no Pod of the PodClique in that pass. When a pin has a conflict, pin no more
  Pods in that pass: that Pod can have a position from an earlier pass. Such a
  pass does not change the capacity.
- A pin that fails for one Pod does not stop the pins of the other Pods, and a
  removal that fails does not stop the other removals. Return the collected
  errors after the pass.
- The placement needs a scheduler that places each pinned Pod by itself, such
  as the default scheduler. KAI schedules the PodClique as one gang and stops
  at a member that cannot run.

# Scheduling Cycles

- `attemptDeadlineSeconds` bounds how long an individual LPR remains pending,
  including waiting for the scheduler to start. It is not a solver budget or a
  deadline for all deployment Pending states, runtime readiness, or asynchronous cleanup.
- Use a nonzero `LPR.status.schedulingStartedAt` when present; otherwise use
  `LPR.metadata.creationTimestamp`. The scheduler supplies a new start when a
  surviving request begins another cycle, including Bound-to-Pending transitions;
  that timestamp takes precedence over the request's original creation time.
- Current-generation `Bound`, `NoFit`, and `Unsupported` states are exempt.
  `Degraded`, `Releasing`, and `Released` are exempt only with a current-generation
  status and a committed execution accepted for that generation.
- Exemption is not readiness: `NoFit` remains pending, and `Bound` still requires
  Grove runtime readiness.
- The deadline is best effort. PCSG observation, manifest resolution and
  desired-state validation precede expiry evaluation. A pending download does
  not block cleanup when the observed template matches the resolved workload.

# Scheduling Failure and Cleanup

- Persist `SchedulingFailed` and observe it in a later reconciliation before
  cleanup. Its timestamp must cover the expired scheduling cycles; a newer cycle
  needs a renewed failure record. Match group, model, ordinal and scheduling
  start in `failedSchedulingStarts`. A current Bound receipt ends that cycle. Keep covered cycles through policy edits
  and renewal for another model. Clear them on retry after the cycles end.
  Older status without this evidence requires a fresh failure before cleanup.
  An edit made before that observation can require a second retry edit.
- Evaluate deadlines only for selected ordinals. A Coherent update can
  keep a removed ordinal alive while its deadline no longer applies.
  Re-evaluate expiry from current request status on every pass. Do not delete
  a request solely because it expired in an earlier pass. The condition records
  failure, not a deletion queue; do not persist an expired-request UID list.
- Evaluate deadline cleanup independently for each workload. One expired model
  request makes its entire workload replica eligible, including sibling model
  requests. Cleanup may remove only a trailing suffix.
  Any interior expired ordinal blocks that workload's deadline scale-down and
  request deletion, even if another expired suffix exists in the same workload.
  For four replicas, expiry at `{2,3}` permits scale to two; `{0}` or `{0,3}`
  permits no cleanup.
- Continue cleanup beyond an already-lowered group count on subsequent passes.
  Delete non-expired siblings before expired requests so a partial failure
  leaves expiry evidence for the next reconciliation.
- A scheduling failure blocks publication, not normal request cleanup after
  explicit DGD scale-in or external scale-in, even when an interior failure
  blocks deadline cleanup. Lower explicitly managed PCSG capacity before
  deleting removed requests; never write externally managed capacity.
- Preserve healthy higher ordinals even when interior failures leave the
  deployment failed or pending indefinitely.

# Input Edits and Retries

- Failure remains in effect for the recorded child generation, preventing
  automatic scale-up or recreation of expired requests.
- A new input revision bypasses previous-revision failure. Resolve the new
  desired state first; if it errors, report that error instead of applying
  deadline cleanup to the old revision.
- Retained requests keep their scheduling timestamps. An already-expired request
  covered by a durable failure uses that record for cleanup even after an input
  edit; preserve its original failure generation so the edit still permits retry.
  A cycle started after the failure needs a new record and can fail the new
  revision. An edit does not reset a retained cycle's deadline. Requests removed
  by the edit follow normal scale-in or replacement cleanup.

# Status and Runtime Artifacts

- `Ready` is the only general outcome condition, with reason `Ready`, `Pending`,
  or `Failed`. Keep `SchedulingFailed` as independent failure and retry evidence,
  not duplicate timestamp/generation fields. An error may replace the Ready
  diagnostic without clearing scheduling failure.
- `Ready.LastTransitionTime` changes only when its boolean status changes.
  Renewing `SchedulingFailed` deliberately gives it a new timestamp even when
  it remains true.
- Derive each component's readiness from its own workload's scheduler receipts and
  Grove roles. The graph is Ready only when every workload is ready; aggregate
  readiness must not overwrite independently observed component readiness.
- Persist child status once at the reconciliation boundary, including early
  errors. Record errors before converting them into bounded deadline retries.
  Advance `ObservedGeneration` after error-free reconciliation, including pending
  or disabled outcomes; this does not imply readiness or freshness of every field.
- Convert workload errors into deadline retries only after deciding generation
  acknowledgement and persisting status. Status-write failures remain errors.
  `reconcileWorkload` preserves its error and puts any bounded deadline retry in
  `ctrl.Result`; only the outer `Reconcile` converts that pair to a successful retry.
- Use the process queue for build and checkpoint confirmations. After a
  restart, confirm each download again. Refresh each success after 24 hours.
  Keep the original completion time when another DGD shares a download.
  Report errors as DGD warning events. Retry after 30 seconds and then two
  minutes. Success or release by the last owner resets the attempt count.
- Release removed build URLs when inputs change. During partial discovery,
  retain the checkpoints of immutable builds that the DGD still selects.
- Read owned Grove roles and LPRs before manifest resolution. Evaluate
  these observations even if a manifest read fails. A resolved build
  excludes superseded scheduler receipts.
  WorkloadApplied records the generation whose rendered layout and spec
  match the observed PCS. It does not certify live capacity.
  Preserve current scheduling failures. A draft
  can have ready Grove instances while a missing Agent request reduces joint
  availability.
- Use observed external capacity to retire excess LPRs after scheduler release.
  Keep readiness pending through finalization. Explicit scale-in requires a
  resolved workload and a matching template. Require fresh confirmations for
  new capacity, new requests, creation and rollout.
- Each build supplies nonempty `lpuUnits`. Runtimes read placement from the
  build, so the operator does not create runtime ConfigMaps.

# Tests

- Pair test files with production files and test behavior in the package that
  owns it. Exercise controller ordering through `Reconcile`; do not retest shared
  synchronization, conversion, or fake-client behavior here.
- Use data-only tables for variations of one function. Keep complex setup and
  multi-reconcile scenarios as separate tests, with their steps visible in the
  test body rather than table callbacks.
- Share constructors, fixture loaders, and the test-client harness, not mutable
  fixtures or a test-only implementation of controller decisions. Use minimal
  native inputs; add compiler fixtures and Grove hierarchies only when relevant.
- Load reusable workloads from `testdata/` and derive child ownership and input
  revisions from them. Construct compiler artifacts programmatically when testing
  malformed or variant binary metadata.
- Use golden files for substantial deterministic output, not scalar assertions.
  Review regenerated diffs; never update expectations merely to silence failures.
- Fake clients do not enforce Grove admission, garbage collection, or RBAC.
  Check API mutability and permissions when changing writes.
- For code changes, run `go test ./...` and `make lint` from `deploy/operator`,
  using the repository's envtest assets. Run LPX race tests for lifecycle changes.
- Regenerate the condition golden with
  `go test ./internal/controller/lpx -run TestPipelineRequestReadyConditionGolden -args -update`.
- Do not write tautological tests.
