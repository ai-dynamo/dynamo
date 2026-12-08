---------------------------- MODULE StateSync ----------------------------
(*
 * Formal TLA+ specification of the HLC + Tombstone + Peer-Snapshot protocol
 * contract implemented by `dynamo-state-sync-core` (`HlcClock`, `HlcVersion`,
 * `StateSyncHandle`) and tombstone-using consumers (e.g. ThunderAgent or
 * keyed KV backends).
 *
 * Explicit scope note:
 *   - Models consumers that use HLC versions, explicit tombstones on delete,
 *     bounded TTL propagation, and peer snapshot recovery.
 *   - `EventPlaneSubjectBus` is delta-only (`request_snapshot` returns
 *     `Unsupported`); snapshot recovery applies to snapshot-capable buses
 *     (e.g. BYO Redis or `InMemoryReplicaCluster`).
 *   - `SessionAffinity` retains its legacy N-2 flat Lamport sequence and
 *     relative TTL refresh for wire compatibility; this spec does not claim
 *     to verify `SessionAffinity`'s legacy wire protocol.
 *
 * Models:
 *   - Per-replica skewed physical clocks within [globalTime - MaxSkew,
 *     globalTime + MaxSkew], including backward NTP adjustments
 *   - Hybrid Logical Clock (pt, lc, writer) with bounded max-drift observe clamp
 *   - Live entries (EntryTtl) and explicit Tombstones (TombstoneTtl)
 *   - Unreliable pub/sub delta network (reordering, duplication, message drops)
 *   - Peer snapshot capture & delayed merge (concurrent with live deltas)
 *   - Replica crash/restart with fresh incarnation writer IDs
 *   - Local Live TTL expiry and Tombstone garbage collection (GC)
 *
 * Properties checked by TLC (see StateSync.cfg and negative configs):
 *   1. TypeOK                  - Well-typed state
 *   2. UniqueVersionValue      - No two writes share (pt, lc, writer) with
 *                                different (kind, val); fails when
 *                                FreshWriterOnRestart = FALSE
 *   3. HlcBoundedDrift         - No peer can push hlc[r].pt past
 *                                physClock[r] + MaxDrift (checked on observe)
 *   4. NoStaleResurrection     - Once an incarnation observes a Tombstone at v,
 *                                no older Live entry (< v) can resurrect via
 *                                delayed delta or peer snapshot; fails when
 *                                TombstoneTtl < EntryTtl + 2 * MaxSkew
 *   5. StoredEntriesWereMinted - Every non-absent entry was legitimately minted
 *   6. PostMergeConvergence    - Applying a mutual snapshot exchange between
 *                                any two replicas (even after drops/restarts)
 *                                yields identical visible maps (CRDT join)
 *)

EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
    Replicas,                   \* Set of replica slots, e.g. {1, 2}
    Keys,                       \* Set of keys, e.g. {"k1"}
    Values,                     \* Set of values, e.g. {"v1", "v2"}
    MaxWrites,                  \* Bound on total Put + Delete operations
    MaxRestarts,                \* Bound on total replica restarts
    MaxSnapshots,               \* Bound on total snapshots taken
    MaxGlobalTime,              \* Bound on true physical time ticks
    MaxSkew,                    \* Max per-replica physical clock skew (+/-)
    MaxDrift,                   \* HLC observe clamp (must be >= 2 * MaxSkew)
    EntryTtl,                   \* Live entry lifetime in clock ticks
    TombstoneTtl,               \* Tombstone retention (safe: > EntryTtl + 2 * MaxSkew)
    FreshWriterOnRestart        \* TRUE = fresh incarnation writer_id on restart

VARIABLES
    globalTime,                 \* Nat: true physical time (starts at MaxSkew)
    physClock,                  \* [Replicas -> Nat]: per-replica skewed wall clock
    writerId,                   \* [Replicas -> Nat]: current incarnation writer ID
    nextWriterId,               \* Nat: allocator for fresh incarnation IDs
    hlc,                        \* [Replicas -> [pt: Nat, lc: Nat]]: per-replica HLC
    store,                      \* [Replicas -> [Keys -> Entry]]
    deltas,                     \* Set of in-flight Delta messages
    snapshots,                  \* Set of in-flight Snapshot messages
    writeCount,                 \* Nat: bounded write counter
    restartCount,               \* Nat: bounded restart counter
    snapshotCount,              \* Nat: bounded snapshot counter
    \* Ghost variables for invariants:
    versionRegistry,            \* Set of [ver, kind, val] ever minted globally
    maxTombstone                \* [Replicas -> [Keys -> Version]]

vars == <<globalTime, physClock, writerId, nextWriterId, hlc, store, deltas, snapshots,
          writeCount, restartCount, snapshotCount, versionRegistry, maxTombstone>>

ZeroHlc == [pt |-> 0, lc |-> 0]
ZeroVer == [pt |-> 0, lc |-> 0, writer |-> 0]
Absent  == [kind |-> "Absent", val |-> "none", ver |-> ZeroVer, expiresAt |-> 0]

VersionGt(v1, v2) ==
    \/ v1.pt > v2.pt
    \/ (v1.pt = v2.pt /\ v1.lc > v2.lc)
    \/ (v1.pt = v2.pt /\ v1.lc = v2.lc /\ v1.writer > v2.writer)

Max(a, b) == IF a >= b THEN a ELSE b

(* Local HLC tick: advances to local physical clock or increments logical counter *)
HlcTickLocal(cur, phys) ==
    IF phys > cur.pt THEN [pt |-> phys, lc |-> 0]
    ELSE [pt |-> cur.pt, lc |-> cur.lc + 1]

(* Remote HLC observe with max-drift clamp (matches hlc.rs HlcClock::observe) *)
HlcObserveRemote(cur, remotePt, remoteLc, phys) ==
    IF remotePt > phys + MaxDrift THEN
        cur
    ELSE IF remotePt > cur.pt THEN
        [pt |-> remotePt, lc |-> remoteLc]
    ELSE IF remotePt = cur.pt THEN
        [pt |-> cur.pt, lc |-> Max(cur.lc, remoteLc)]
    ELSE
        cur

(* Entry expiry judged against replica r's local physical clock *)
IsExpiredLiveAt(e, now) ==
    e.kind = "Live" /\ now >= e.expiresAt

EffectiveEntryAt(e, now) ==
    IF IsExpiredLiveAt(e, now) THEN Absent ELSE e

(* Merge rule: never let an older incoming entry overwrite a stored entry's
 * version, even if the stored Live entry has already expired locally. *)
MergeEntryAt(cur, incoming, now) ==
    LET inc == EffectiveEntryAt(incoming, now)
    IN
    IF cur.kind = "Absent" THEN inc
    ELSE IF inc.kind = "Absent" THEN cur
    ELSE IF VersionGt(inc.ver, cur.ver) THEN inc
    ELSE cur

MaxVersion(v1, v2) ==
    IF VersionGt(v1, v2) THEN v1 ELSE v2

-----------------------------------------------------------------------------

Init ==
    /\ globalTime = MaxSkew
    /\ physClock = [r \in Replicas |-> MaxSkew]
    /\ writerId = [r \in Replicas |-> r]
    /\ nextWriterId = Cardinality(Replicas) + 1
    /\ hlc = [r \in Replicas |-> [pt |-> MaxSkew, lc |-> 0]]
    /\ store = [r \in Replicas |-> [k \in Keys |-> Absent]]
    /\ deltas = {}
    /\ snapshots = {}
    /\ writeCount = 0
    /\ restartCount = 0
    /\ snapshotCount = 0
    /\ versionRegistry = {}
    /\ maxTombstone = [r \in Replicas |-> [k \in Keys |-> ZeroVer]]

(* True physical time advances; each replica's clock advances by 1 within skew *)
Tick ==
    /\ globalTime < MaxGlobalTime
    /\ globalTime' = globalTime + 1
    /\ physClock' = [r \in Replicas |-> physClock[r] + 1]
    /\ UNCHANGED <<writerId, nextWriterId, hlc, store, deltas, snapshots,
                   writeCount, restartCount, snapshotCount,
                   versionRegistry, maxTombstone>>

(* Per-replica clock skew / NTP adjustment (including backward step within MaxSkew) *)
SkewClock(r, newPhys) ==
    /\ newPhys \in (globalTime - MaxSkew)..(globalTime + MaxSkew)
    /\ newPhys /= physClock[r]
    /\ physClock' = [physClock EXCEPT ![r] = newPhys]
    /\ UNCHANGED <<globalTime, writerId, nextWriterId, hlc, store, deltas, snapshots,
                   writeCount, restartCount, snapshotCount,
                   versionRegistry, maxTombstone>>

(* Local Put on replica r for key k with value v.
 * Anchor expiresAt to nextHlc.pt (monotonic with HLC), not a lagging physClock. *)
Put(r, k, v) ==
    /\ writeCount < MaxWrites
    /\ LET now     == physClock[r]
           nextHlc == HlcTickLocal(hlc[r], now)
           ver     == [pt |-> nextHlc.pt, lc |-> nextHlc.lc, writer |-> writerId[r]]
           entry   == [kind |-> "Live", val |-> v, ver |-> ver,
                       expiresAt |-> nextHlc.pt + EntryTtl]
           msg     == [src |-> r, key |-> k, entry |-> entry]
       IN
       /\ hlc' = [hlc EXCEPT ![r] = nextHlc]
       /\ store' = [store EXCEPT ![r][k] = MergeEntryAt(@, entry, now)]
       /\ deltas' = deltas \union {msg}
       /\ writeCount' = writeCount + 1
       /\ versionRegistry' = versionRegistry \union {[ver |-> ver, kind |-> "Live", val |-> v]}
       /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, snapshots,
                      restartCount, snapshotCount, maxTombstone>>

(* Local Delete on replica r for key k: writes a Tombstone retained for TombstoneTtl *)
Delete(r, k) ==
    /\ writeCount < MaxWrites
    /\ EffectiveEntryAt(store[r][k], physClock[r]).kind = "Live"
    /\ LET now     == physClock[r]
           nextHlc == HlcTickLocal(hlc[r], now)
           ver     == [pt |-> nextHlc.pt, lc |-> nextHlc.lc, writer |-> writerId[r]]
           entry   == [kind |-> "Tombstone", val |-> "none", ver |-> ver,
                       expiresAt |-> nextHlc.pt + TombstoneTtl]
           msg     == [src |-> r, key |-> k, entry |-> entry]
       IN
       /\ hlc' = [hlc EXCEPT ![r] = nextHlc]
       /\ store' = [store EXCEPT ![r][k] = MergeEntryAt(@, entry, now)]
       /\ deltas' = deltas \union {msg}
       /\ writeCount' = writeCount + 1
       /\ versionRegistry' = versionRegistry \union {[ver |-> ver, kind |-> "Tombstone", val |-> "none"]}
       /\ maxTombstone' = [maxTombstone EXCEPT ![r][k] = MaxVersion(@, ver)]
       /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, snapshots,
                      restartCount, snapshotCount>>

(* Deliver any in-flight delta to replica r (out-of-order, possibly duplicate) *)
RecvDelta(r, msg) ==
    /\ msg \in deltas
    /\ msg.src /= r
    /\ LET now     == physClock[r]
           k       == msg.key
           inc     == msg.entry
           nextHlc == HlcObserveRemote(hlc[r], inc.ver.pt, inc.ver.lc, now)
           merged  == MergeEntryAt(store[r][k], inc, now)
       IN
       /\ hlc' = [hlc EXCEPT ![r] = nextHlc]
       /\ store' = [store EXCEPT ![r][k] = merged]
       /\ maxTombstone' = [maxTombstone EXCEPT ![r][k] =
              IF merged.kind = "Tombstone" THEN MaxVersion(@, merged.ver) ELSE @]
       /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, deltas, snapshots,
                      writeCount, restartCount, snapshotCount, versionRegistry>>

(* Unreliable network drops an in-flight delta *)
DropDelta(msg) ==
    /\ msg \in deltas
    /\ deltas' = deltas \ {msg}
    /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, hlc, store, snapshots,
                   writeCount, restartCount, snapshotCount, versionRegistry, maxTombstone>>

(* Peer src captures a snapshot of non-expired entries + tombstones + HLC for dst *)
TakeSnapshot(src, dst) ==
    /\ snapshotCount < MaxSnapshots
    /\ src /= dst
    /\ LET snapStore == [k \in Keys |-> EffectiveEntryAt(store[src][k], physClock[src])]
           snap      == [src |-> src, dst |-> dst, snapHlc |-> hlc[src], snapStore |-> snapStore]
       IN
       /\ snapshots' = snapshots \union {snap}
       /\ snapshotCount' = snapshotCount + 1
       /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, hlc, store, deltas,
                      writeCount, restartCount, versionRegistry, maxTombstone>>

(* Replica dst merges a previously captured snapshot (possibly stale relative to live deltas) *)
ApplySnapshot(dst, snap) ==
    /\ snap \in snapshots
    /\ snap.dst = dst
    /\ LET now      == physClock[dst]
           nextHlc  == HlcObserveRemote(hlc[dst], snap.snapHlc.pt, snap.snapHlc.lc, now)
           newStore == [k \in Keys |-> MergeEntryAt(store[dst][k], snap.snapStore[k], now)]
       IN
       /\ hlc' = [hlc EXCEPT ![dst] = nextHlc]
       /\ store' = [store EXCEPT ![dst] = newStore]
       /\ maxTombstone' = [maxTombstone EXCEPT ![dst] = [k \in Keys |->
              IF newStore[k].kind = "Tombstone"
              THEN MaxVersion(maxTombstone[dst][k], newStore[k].ver)
              ELSE maxTombstone[dst][k]]]
       /\ snapshots' = snapshots \ {snap}
       /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, deltas,
                      writeCount, restartCount, snapshotCount, versionRegistry>>

(* Replica r crashes and restarts with empty memory, seeded from its local physClock *)
Restart(r) ==
    /\ restartCount < MaxRestarts
    /\ LET newId == IF FreshWriterOnRestart THEN nextWriterId ELSE writerId[r]
       IN
       /\ writerId' = [writerId EXCEPT ![r] = newId]
       /\ nextWriterId' = IF FreshWriterOnRestart THEN nextWriterId + 1 ELSE nextWriterId
       /\ hlc' = [hlc EXCEPT ![r] = [pt |-> physClock[r], lc |-> 0]]
       /\ store' = [store EXCEPT ![r] = [k \in Keys |-> Absent]]
       /\ maxTombstone' = [maxTombstone EXCEPT ![r] = [k \in Keys |-> ZeroVer]]
       /\ restartCount' = restartCount + 1
       /\ UNCHANGED <<globalTime, physClock, deltas, snapshots,
                      writeCount, snapshotCount, versionRegistry>>

(* Reap an expired Live entry locally once the skew grace window has passed *)
ExpireLive(r, k) ==
    /\ store[r][k].kind = "Live"
    /\ physClock[r] >= store[r][k].expiresAt + 2 * MaxSkew
    /\ store' = [store EXCEPT ![r][k] = Absent]
    /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, hlc, deltas, snapshots,
                   writeCount, restartCount, snapshotCount, versionRegistry, maxTombstone>>

(* Garbage-collect a tombstone once its TombstoneTtl has elapsed on local physClock *)
GcTombstone(r, k) ==
    /\ store[r][k].kind = "Tombstone"
    /\ physClock[r] >= store[r][k].expiresAt
    /\ store' = [store EXCEPT ![r][k] = Absent]
    /\ UNCHANGED <<globalTime, physClock, writerId, nextWriterId, hlc, deltas, snapshots,
                   writeCount, restartCount, snapshotCount, versionRegistry, maxTombstone>>

Next ==
    \/ Tick
    \/ \E r \in Replicas, p \in (globalTime - MaxSkew)..(globalTime + MaxSkew) : SkewClock(r, p)
    \/ \E r \in Replicas, k \in Keys, v \in Values : Put(r, k, v)
    \/ \E r \in Replicas, k \in Keys : Delete(r, k)
    \/ \E r \in Replicas, m \in deltas : RecvDelta(r, m)
    \/ \E m \in deltas : DropDelta(m)
    \/ \E src \in Replicas, dst \in Replicas : TakeSnapshot(src, dst)
    \/ \E dst \in Replicas, s \in snapshots : ApplySnapshot(dst, s)
    \/ \E r \in Replicas : Restart(r)
    \/ \E r \in Replicas, k \in Keys : ExpireLive(r, k)
    \/ \E r \in Replicas, k \in Keys : GcTombstone(r, k)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Safety & CRDT Convergence Invariants *)

ValidVer(v) == v.pt \in Nat /\ v.lc \in Nat /\ v.writer \in Nat

ValidEntry(e) ==
    /\ e.kind \in {"Absent", "Live", "Tombstone"}
    /\ ValidVer(e.ver)
    /\ e.expiresAt \in Nat

TypeOK ==
    /\ globalTime \in Nat
    /\ \A r \in Replicas :
        /\ physClock[r] \in Nat
        /\ physClock[r] >= globalTime - MaxSkew
        /\ physClock[r] <= globalTime + MaxSkew
        /\ hlc[r].pt \in Nat /\ hlc[r].lc \in Nat /\ writerId[r] \in Nat
    /\ \A r \in Replicas, k \in Keys : ValidEntry(store[r][k])

(* 1. Every minted (pt, lc, writer) uniquely identifies ONE (kind, val).
 *    Tested negatively in StateSync_NegReuseWriter.cfg. *)
UniqueVersionValue ==
    \A a, b \in versionRegistry :
        a.ver = b.ver => (a.kind = b.kind /\ a.val = b.val)

(* 2. Local HLC physical time stays bounded within MaxDrift + 2*MaxSkew of globalTime
 *    (even under clock skew and backward NTP steps). *)
HlcBoundedDrift ==
    \A r \in Replicas :
        hlc[r].pt <= globalTime + MaxSkew + MaxDrift

(* 3. Once a replica observes a Tombstone at version v, no older Live entry
 *    (ver < v) can ever resurrect via delayed delta or peer snapshot, even
 *    under per-replica clock skew and backward NTP adjustments.
 *    Tested negatively in StateSync_NegShortTombstone.cfg. *)
NoStaleResurrection ==
    \A r \in Replicas, k \in Keys :
        LET e == EffectiveEntryAt(store[r][k], physClock[r])
        IN (e.kind = "Live" /\ maxTombstone[r][k] /= ZeroVer)
            => VersionGt(e.ver, maxTombstone[r][k])

(* 4. Every non-absent entry in any replica's store was legitimately minted. *)
StoredEntriesWereMinted ==
    \A r \in Replicas, k \in Keys :
        store[r][k].kind /= "Absent" =>
            [ver |-> store[r][k].ver, kind |-> store[r][k].kind, val |-> store[r][k].val] \in versionRegistry

(* 5. Post-drop / post-restart snapshot convergence (CRDT join commutativity):
 *    At any reachable state (including after arbitrary drops and restarts),
 *    exchanging snapshots in both directions between any pair of replicas
 *    yields identical merged entries at any common evaluation time. *)
VisibleAt(e, now) ==
    LET eff == EffectiveEntryAt(e, now)
    IN IF eff.kind = "Live" THEN eff.val ELSE "absent"

PostMergeConvergence ==
    \A r1, r2 \in Replicas, k \in Keys :
        LET m1 == MergeEntryAt(store[r1][k], store[r2][k], globalTime)
            m2 == MergeEntryAt(store[r2][k], store[r1][k], globalTime)
        IN VisibleAt(m1, globalTime) = VisibleAt(m2, globalTime)

=============================================================================
