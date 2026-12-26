/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SlimeClusterMap — the system overview of the Slime tutorial, drawn like the
 * system-design diagram from the Slime docs review: the two operators on top,
 * KubeRay's Ray cluster on the left, where Slime trains, Dynamo's inference
 * Pods on the right, where the engines serve the rollouts, and the shared
 * volume below, with the rollout, engine-control, and weight paths between
 * them. Every box takes its owner's color, so the overview needs no clicks.
 *
 * The two buttons above the diagram follow the two objects that the tutorial
 * applies, the DynamoGraphDeployment and the RayJob. Each one blurs and
 * darkens the parts that its object doesn't involve, then plays what happens
 * after you apply it, step by step: the diagram's own arrows light up in
 * order while labeled packets travel along them, and Pods appear or disappear
 * when a step creates or deletes them. The step list below the diagram
 * follows the playback. Hovering, focusing, or clicking a step stops playback
 * and isolates that step, with its packets looping. Readers who prefer
 * reduced motion get every step drawn at once and no packets.
 *
 * Its Pods and paths follow the Slime tutorial pages: one frontend and two
 * SGLang worker Pods from the DGD, and a head-only Ray cluster from the
 * RayJob, on three GPUs. Keep them in step with the tutorial.
 *
 * WHY "use client": it keeps the selection and the playback position, and
 * runs the playback timer. Only effects and event handlers touch window, so
 * the server renders the overview with nothing selected.
 *
 * The CSS lives in SlimeClusterMapStyles.tsx, where check_style_components.py
 * guards it. The page-usage example is in README.md.
 */
"use client";

import { type CSSProperties, type ReactNode, useEffect, useState } from "react";

import { SlimeClusterMapStyles } from "./SlimeClusterMapStyles";

type SelId = "dgd" | "rayjob";
type Lens = "green" | "violet";
type Owner = "dynamo" | "slime" | "kuberay" | "kubernetes";
type Tone = "green" | "amber" | "violet";
type Pt = readonly [number, number];
type Box = { x: number; y: number; w: number; h: number };

/** Time for a packet to travel one arrow, which is also how long the arrow takes to draw. */
const TRAVEL_S = 1.1;
/** Time on a step after its last packet arrives. */
const HOLD_S = 1.3;
/** The shortest time on a step. */
const MIN_STEP_S = 2.4;

/** A text in the diagram. Sizes are viewBox units, which render at about half their size. */
type Txt = {
  text: string;
  x: number;
  y: number;
  size: number;
  ink: "own" | "text" | "muted" | "green" | "amber" | "violet";
  bold?: boolean;
  caps?: boolean;
  anchor?: "middle" | "end";
};

type Card = {
  id: string;
  owner: Owner;
  /** Operators, zones, and Slime's parts are tinted; Pods, the frontend, and storage are white. */
  kind: "operator" | "zone" | "pod" | "part" | "serve" | "group" | "storage";
  box: Box;
  rx: number;
  /** Shown as the box's native tooltip. */
  title?: string;
  texts: readonly Txt[];
  /** A CPU or GPU tag, white on a tinted box and tinted on a white one. */
  tag?: { text: string; x: number; y: number; w: number };
  /** The bar at the start of the storage box. */
  accent?: Box;
};

/** Every box, in paint order, at the coordinates of the system-design diagram. */
const CARDS: readonly Card[] = [
  {
    id: "raycluster",
    owner: "kuberay",
    kind: "zone",
    box: { x: 64, y: 342, w: 490, h: 478 },
    rx: 14,
    title:
      "The RayCluster that KubeRay creates from the RayJob. A bigger run adds groups of worker Pods; this one has only the head Pod.",
    texts: [
      { text: "RAY CLUSTER", x: 86, y: 372, size: 15, ink: "own", bold: true, caps: true },
      { text: "Single Ray head Pod in this tutorial", x: 86, y: 398, size: 18, ink: "muted" },
    ],
  },
  {
    id: "dynamo",
    owner: "dynamo",
    kind: "zone",
    box: { x: 824, y: 342, w: 512, h: 478 },
    rx: 14,
    title: "The three Pods of the slime-sglang DynamoGraphDeployment.",
    texts: [
      { text: "DYNAMO INFERENCE", x: 846, y: 372, size: 15, ink: "own", bold: true, caps: true },
      { text: "DynamoGraphDeployment · 3 Pods", x: 846, y: 398, size: 18, ink: "muted" },
    ],
  },
  {
    id: "head",
    owner: "kuberay",
    kind: "pod",
    box: { x: 86, y: 414, w: 446, h: 384 },
    rx: 12,
    title: "Ray head Pod, in the Slime image. It requests 1 GPU, 16 CPUs, and 200 GiB of memory, and mounts /data.",
    texts: [{ text: "RAY HEAD POD", x: 108, y: 439, size: 14, ink: "muted", bold: true, caps: true }],
  },
  {
    id: "slime",
    owner: "slime",
    kind: "part",
    box: { x: 108, y: 456, w: 402, h: 126 },
    rx: 10,
    title: "The Slime driver: Slime's train.py, which Ray runs on the head Pod's CPUs.",
    texts: [
      { text: "Slime", x: 128, y: 487, size: 26, ink: "own", bold: true },
      { text: "Drives the reinforcement learning loop", x: 128, y: 514, size: 18, ink: "text" },
      { text: "Samples prompts · scores math answers", x: 128, y: 541, size: 16, ink: "muted" },
      { text: "Coordinates rollouts and weight updates", x: 128, y: 565, size: 16, ink: "muted" },
    ],
    tag: { text: "CPU", x: 441, y: 470, w: 51 },
  },
  {
    id: "megatron",
    owner: "slime",
    kind: "part",
    box: { x: 108, y: 642, w: 402, h: 132 },
    rx: 10,
    title: "The Megatron-LM trainer, a Ray actor that Slime starts on the head Pod's GPU.",
    texts: [
      { text: "Megatron-LM trainer", x: 128, y: 675, size: 24, ink: "own", bold: true },
      { text: "GRPO policy optimization", x: 128, y: 711, size: 18, ink: "text" },
      { text: "Training GPU is separate from inference", x: 128, y: 747, size: 16, ink: "muted" },
    ],
    tag: { text: "1 GPU", x: 402, y: 688, w: 90 },
  },
  {
    id: "frontend",
    owner: "dynamo",
    kind: "serve",
    box: { x: 852, y: 456, w: 456, h: 126 },
    rx: 10,
    title: "frontend Pod, in the dynamo-frontend image. The slime-sglang-frontend Service exposes it on port 8000.",
    texts: [
      { text: "Dynamo frontend", x: 872, y: 488, size: 26, ink: "own", bold: true },
      { text: "POST /generate · :8000", x: 872, y: 517, size: 19, ink: "text" },
      { text: "Routes each rollout to one engine", x: 872, y: 548, size: 17, ink: "muted" },
      { text: "Round-robin in the tutorial", x: 872, y: 570, size: 15.5, ink: "muted" },
    ],
    tag: { text: "CPU", x: 1239, y: 470, w: 51 },
  },
  {
    id: "engines",
    owner: "dynamo",
    kind: "group",
    box: { x: 840, y: 634, w: 480, h: 166 },
    rx: 10,
    texts: [],
  },
  ...[0, 1].map(
    (index): Card => ({
      id: `w${index}`,
      owner: "dynamo",
      kind: "serve",
      box: { x: 852 + index * 240, y: 648, w: 216, h: 136 },
      rx: 10,
      title: `worker-${index} Pod, in the sglang-runtime image. It requests 1 GPU and mounts /data. The slime-sglang-engine-${index} Service exposes SGLang's own API on port 30000.`,
      texts: [
        { text: `worker-${index} Pod`, x: 868 + index * 240, y: 673, size: 15, ink: "muted", bold: true },
        { text: "SGLang engine", x: 868 + index * 240, y: 703, size: 22, ink: "own", bold: true },
        { text: "+ Dynamo sidecar", x: 868 + index * 240, y: 760, size: 17, ink: "muted" },
      ],
      tag: { text: "1 GPU", x: 986 + index * 240, y: 714, w: 66 },
    }),
  ),
  {
    id: "op-kuberay",
    owner: "kuberay",
    kind: "operator",
    box: { x: 64, y: 200, w: 490, h: 101 },
    rx: 12,
    title:
      "The KubeRay operator, a Pod that the kuberay-operator Helm chart installs once per cluster. It watches RayJobs and RayClusters.",
    texts: [
      { text: "KubeRay operator", x: 84, y: 229, size: 24, ink: "own", bold: true },
      { text: "Creates the Ray cluster and job submitter", x: 84, y: 255, size: 18, ink: "own" },
      { text: "Cleans up the Ray cluster after training finishes", x: 84, y: 280, size: 16, ink: "muted" },
    ],
  },
  {
    id: "op-dynamo",
    owner: "dynamo",
    kind: "operator",
    box: { x: 824, y: 200, w: 512, h: 101 },
    rx: 12,
    title:
      "The Dynamo operator, a Pod that the dynamo-platform Helm chart installs once per cluster. It watches DynamoGraphDeployments.",
    texts: [
      { text: "Dynamo operator", x: 844, y: 229, size: 24, ink: "own", bold: true },
      { text: "Reconciles a DynamoGraphDeployment (DGD)", x: 844, y: 255, size: 18, ink: "own" },
      { text: "Keeps the frontend and SGLang worker Pods running", x: 844, y: 280, size: 16, ink: "muted" },
    ],
  },
  {
    id: "volume",
    owner: "kubernetes",
    kind: "storage",
    box: { x: 156, y: 883, w: 1088, h: 95 },
    rx: 12,
    title:
      "The slime-data PersistentVolumeClaim from Installation and Setup. It is ReadWriteMany, so Pods on different nodes can mount it at the same time.",
    texts: [
      { text: "SHARED STORAGE", x: 201, y: 915, size: 14, ink: "muted", bold: true, caps: true },
      { text: "slime-data PVC", x: 201, y: 947, size: 25, ink: "text", bold: true },
      { text: "Mounted at /data by the Ray head and both SGLang workers", x: 476, y: 917, size: 18, ink: "text" },
      {
        text: "Model + dataset · /data/weight-updates · disk-based weight sync",
        x: 476,
        y: 948,
        size: 16,
        ink: "muted",
      },
    ],
    accent: { x: 176, y: 905, w: 7, h: 49 },
  },
];

/** The objects that you apply, each in the operator that watches it. */
const OBJECTS: ReadonlyArray<{ id: string; owner: Owner; text: string; box: Box; title: string }> = [
  {
    id: "obj-rayjob",
    owner: "kuberay",
    text: "RayJob",
    box: { x: 414, y: 207, w: 120, h: 25 },
    title: "The RayJob that you apply to start training.",
  },
  {
    id: "obj-dgd",
    owner: "dynamo",
    text: "DGD",
    box: { x: 1196, y: 207, w: 120, h: 25 },
    title: "The slime-sglang DynamoGraphDeployment that you apply to serve the rollouts.",
  },
];

/** Containers come into focus with what they hold. Inner containers come first. */
const CONTAINS: ReadonlyArray<readonly [string, readonly string[]]> = [
  ["engines", ["w0", "w1"]],
  ["dynamo", ["frontend", "engines"]],
  ["head", ["slime", "megatron"]],
  ["raycluster", ["head"]],
  ["op-kuberay", ["obj-rayjob"]],
  ["op-dynamo", ["obj-dgd"]],
];

type ArrowId =
  | "mgRay"
  | "mgDynamo"
  | "train"
  | "rollouts"
  | "tokens"
  | "control"
  | "route0"
  | "route1"
  | "write"
  | "load0"
  | "load1";

/**
 * Every arrow, as a polyline: solid for data, dashed for engine control and
 * for an operator managing what it created. Each takes the color of what it
 * carries: green for generation and the engines' loads, amber for Slime's
 * training and control, and the operator's color for management.
 */
type ArrowSpec = { points: readonly Pt[]; tone: Tone; kind: "data" | "control" | "manage"; both?: boolean };

const ARROWS: Record<ArrowId, ArrowSpec> = {
  mgRay: { points: [[309, 301], [309, 342]], tone: "violet", kind: "manage" },
  mgDynamo: { points: [[1080, 301], [1080, 342]], tone: "green", kind: "manage" },
  train: { points: [[309, 582], [309, 642]], tone: "amber", kind: "data", both: true },
  rollouts: { points: [[510, 490], [852, 490]], tone: "green", kind: "data" },
  tokens: { points: [[852, 539], [510, 539]], tone: "green", kind: "data" },
  control: { points: [[510, 562], [584, 562], [584, 718], [840, 718]], tone: "amber", kind: "control" },
  route0: { points: [[1080, 582], [1080, 612], [960, 612], [960, 648]], tone: "green", kind: "data" },
  route1: { points: [[1080, 582], [1080, 612], [1200, 612], [1200, 648]], tone: "green", kind: "data" },
  write: { points: [[309, 774], [309, 883]], tone: "amber", kind: "data" },
  load0: { points: [[960, 883], [960, 784]], tone: "green", kind: "data" },
  load1: { points: [[1200, 883], [1200, 784]], tone: "green", kind: "data" },
};

/** The labels on the arrows. A selection keeps a label in focus once its path uses one of the label's arrows. */
const LINE_LABELS: ReadonlyArray<{ arrows: readonly ArrowId[]; texts: readonly Txt[] }> = [
  { arrows: ["mgRay"], texts: [{ text: "manages", x: 328, y: 327, size: 15, ink: "muted" }] },
  { arrows: ["mgDynamo"], texts: [{ text: "manages", x: 1099, y: 327, size: 15, ink: "muted" }] },
  {
    arrows: ["train"],
    texts: [
      { text: "scored samples ↓", x: 328, y: 607, size: 15, ink: "amber" },
      { text: "updated policy ↑", x: 328, y: 629, size: 15, ink: "amber" },
    ],
  },
  {
    arrows: ["rollouts"],
    texts: [
      { text: "Rollout requests", x: 681, y: 459, size: 19, ink: "green", bold: true, anchor: "middle" },
      { text: "token IDs", x: 681, y: 480, size: 15, ink: "muted", anchor: "middle" },
    ],
  },
  {
    arrows: ["tokens"],
    texts: [{ text: "tokens + log-probabilities", x: 681, y: 530, size: 16, ink: "green", anchor: "middle" }],
  },
  {
    arrows: ["control"],
    texts: [
      { text: "Direct engine control", x: 702, y: 652, size: 18, ink: "amber", bold: true, anchor: "middle" },
      { text: "Each engine · HTTP :30000", x: 702, y: 677, size: 16, ink: "muted", anchor: "middle" },
      { text: "Bypasses the frontend", x: 702, y: 699, size: 15, ink: "muted", anchor: "middle" },
      { text: "Read /server_info at startup", x: 702, y: 746, size: 15, ink: "amber", anchor: "middle" },
      { text: "Pause → reload → resume", x: 702, y: 768, size: 15, ink: "amber", anchor: "middle" },
      { text: "/update_weights_from_disk", x: 702, y: 790, size: 15, ink: "amber", anchor: "middle" },
    ],
  },
  { arrows: ["write"], texts: [{ text: "Write full weight checkpoints", x: 330, y: 856, size: 16, ink: "amber" }] },
  {
    arrows: ["load0", "load1"],
    texts: [{ text: "Load updated weights", x: 1080, y: 855, size: 16, ink: "green", anchor: "middle" }],
  },
];

const HEAD_LENGTH = 8.5;
const HEAD_HALF_WIDTH = 5;

const round2 = (value: number) => Math.round(value * 100) / 100;

/** The point `distance` along the line from `from` toward `to`. */
function towards(from: Pt, to: Pt, distance: number): Pt {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const length = Math.hypot(dx, dy) || 1;
  return [from[0] + (dx / length) * distance, from[1] + (dy / length) * distance];
}

/** An open arrowhead at `tip`, for a line that arrives from `from`. */
function chevron(tip: Pt, from: Pt): string {
  const [baseX, baseY] = towards(tip, from, HEAD_LENGTH);
  const dx = tip[0] - from[0];
  const dy = tip[1] - from[1];
  const length = Math.hypot(dx, dy) || 1;
  const nx = (-dy / length) * HEAD_HALF_WIDTH;
  const ny = (dx / length) * HEAD_HALF_WIDTH;
  return `M${round2(baseX + nx)} ${round2(baseY + ny)} L${round2(tip[0])} ${round2(tip[1])} L${round2(baseX - nx)} ${round2(baseY - ny)}`;
}

/** A polyline with rounded corners. */
function linePath(points: readonly Pt[], radius = 8): string {
  const at = (point: Pt) => `${round2(point[0])} ${round2(point[1])}`;
  let d = `M${at(points[0])}`;
  for (let index = 1; index < points.length - 1; index += 1) {
    const corner = points[index];
    const before = points[index - 1];
    const after = points[index + 1];
    const inLength = Math.hypot(corner[0] - before[0], corner[1] - before[1]);
    const outLength = Math.hypot(after[0] - corner[0], after[1] - corner[1]);
    const r = Math.min(radius, inLength / 2, outLength / 2);
    d += ` L${at(towards(corner, before, r))} Q${at(corner)} ${at(towards(corner, after, r))}`;
  }
  return `${d} L${at(points[points.length - 1])}`;
}

/** The arrow's line, stopped just short of each tip so a round cap doesn't poke out, its heads, and the full path for packets. */
function drawArrow(spec: ArrowSpec): { d: string; heads: string[]; motion: string } {
  const points: Pt[] = [...spec.points];
  const last = points.length - 1;
  const heads = [chevron(spec.points[last], spec.points[last - 1])];
  points[last] = towards(spec.points[last], spec.points[last - 1], 1);
  if (spec.both) {
    heads.push(chevron(spec.points[0], spec.points[1]));
    points[0] = towards(spec.points[0], spec.points[1], 1);
  }
  return { d: linePath(points), heads, motion: linePath(spec.points) };
}

const DRAWN = Object.fromEntries(
  (Object.keys(ARROWS) as ArrowId[]).map((id) => [id, drawArrow(ARROWS[id])]),
) as Record<ArrowId, { d: string; heads: string[]; motion: string }>;

/** One packet on one arrow, `at` seconds after its step starts. */
type Hop = { arrow: ArrowId; label?: string; reverse?: boolean; at?: number };

type Step = {
  text: ReactNode;
  hops?: readonly Hop[];
  /** Elements that don't exist before this step. They appear when the last packet arrives. */
  creates?: readonly string[];
  /** Create at the start of the step instead, for an element that a packet leaves from. */
  createsFirst?: boolean;
  /** Elements that this step deletes. */
  deletes?: readonly string[];
  /** Elements that the step reaches. They pulse when the last packet arrives and stay in focus. */
  lights?: readonly string[];
  /** Where the step's number sits in the diagram. */
  badge: Pt;
  /** More copies of the number, for a step whose arrows are apart. */
  also?: readonly Pt[];
};

type Selection = {
  id: SelId;
  lens: Lens;
  /** Who owns the object, above its name in the panel. */
  group: string;
  label: string;
  /** The definition at the top of the panel. */
  tip: string;
  /** In focus for the whole path. The other parts join as the steps reach them. */
  focus: readonly string[];
  steps: readonly Step[];
};

const SELECTIONS: readonly Selection[] = [
  {
    id: "dgd",
    lens: "green",
    group: "Dynamo",
    label: "DynamoGraphDeployment",
    tip: "Dynamo's object for an inference deployment, here one frontend and two SGLang workers that serve Slime's rollouts.",
    focus: ["op-dynamo", "obj-dgd", "dynamo", "frontend", "engines", "w0", "w1", "volume"],
    steps: [
      {
        text: "You apply the DGD with kubectl. The API server stores it, and the Dynamo operator, which watches for DGDs, picks it up.",
        creates: ["obj-dgd"],
        createsFirst: true,
        lights: ["op-dynamo"],
        badge: [1180, 219.5],
      },
      {
        text: "The operator creates a Pod for each component, the frontend and two SGLang workers, and a Service for the frontend on port 8000. Kubernetes puts each worker on a node with a free GPU.",
        hops: [{ arrow: "mgDynamo", label: "3 Pods" }],
        creates: ["dynamo", "frontend", "engines", "w0", "w1"],
        badge: [1080, 321],
      },
      {
        text: "Each engine loads Qwen3-0.6B from the shared volume at /data onto its GPU, and its Dynamo sidecar registers it with the frontend.",
        hops: [
          { arrow: "load0", label: "model" },
          { arrow: "load1", label: "model" },
        ],
        lights: ["w0", "w1"],
        badge: [960, 834],
        also: [[1200, 834]],
      },
      {
        text: "The frontend serves /generate on port 8000 and sends each request to one engine, round-robin.",
        hops: [
          { arrow: "route0", label: "request" },
          { arrow: "route1", label: "request" },
        ],
        lights: ["w0", "w1"],
        badge: [1040, 596],
      },
      {
        text: "The operator keeps the three Pods running until you delete the DGD, so inference stays up after the training job ends.",
        lights: ["dynamo"],
        badge: [824, 342],
      },
    ],
  },
  {
    id: "rayjob",
    lens: "violet",
    group: "KubeRay",
    label: "RayJob",
    tip: "KubeRay's object for one run: the Ray cluster to create, the command to run on it, and what to do when the command ends.",
    focus: ["op-kuberay", "obj-rayjob", "raycluster", "head", "slime", "megatron", "volume"],
    steps: [
      {
        text: "You apply the RayJob with kubectl. The API server stores it, and the KubeRay operator picks it up.",
        creates: ["obj-rayjob"],
        createsFirst: true,
        lights: ["op-kuberay"],
        badge: [398, 219.5],
      },
      {
        text: "KubeRay creates the Ray cluster that the RayJob describes, here a single head Pod, and Kubernetes puts it on a node with a free GPU.",
        hops: [{ arrow: "mgRay", label: "head Pod" }],
        creates: ["raycluster", "head"],
        badge: [309, 321],
      },
      {
        text: "When Ray is up, KubeRay starts a submitter Pod, which runs ray job submit. Ray runs Slime's training script, which starts the Megatron-LM trainer on the GPU and reads /server_info from each engine directly on port 30000.",
        hops: [{ arrow: "control", label: "/server_info", at: 0.7 }],
        creates: ["slime", "megatron"],
        createsFirst: true,
        lights: ["w0", "w1"],
        badge: [108, 456],
        also: [[584, 600]],
      },
      {
        text: "Each round, Slime sends 64 rollout requests through the frontend, which spreads them across the engines, and scores the answers that stream back. Megatron-LM then trains one GRPO step on them.",
        hops: [
          { arrow: "rollouts", label: "prompts" },
          { arrow: "route0", label: "prompt", at: 1.1 },
          { arrow: "route1", label: "prompt", at: 1.1 },
          { arrow: "tokens", label: "tokens", at: 2.2 },
          { arrow: "train", label: "samples", at: 3.3 },
        ],
        lights: ["frontend", "w0", "w1", "megatron"],
        badge: [600, 490],
      },
      {
        text: "Megatron-LM writes the new weights to /data as a full checkpoint. Slime pauses each engine, has it reload the weights from /data, and resumes it.",
        hops: [
          { arrow: "write", label: "v2" },
          { arrow: "control", label: "reload", at: 1.1 },
          { arrow: "load0", label: "v2", at: 2.2 },
          { arrow: "load1", label: "v2", at: 2.2 },
        ],
        lights: ["w0", "w1"],
        badge: [309, 845],
      },
      {
        text: "60 seconds after the job ends, KubeRay deletes the Ray cluster and frees its GPU. The DGD keeps serving.",
        deletes: ["raycluster", "head", "slime", "megatron"],
        lights: ["frontend", "w0", "w1"],
        badge: [64, 342],
      },
    ],
  },
];

/** When a step's last packet arrives, in seconds after the step starts. */
const arrival = (step: Step) => Math.max(0, ...(step.hops ?? []).map((hop) => (hop.at ?? 0) + TRAVEL_S));
const stepSeconds = (step: Step) => Math.max(MIN_STEP_S, arrival(step) + HOLD_S);
/** How long one loop of an isolated step's packets takes. */
const loopSeconds = (step: Step) => Math.max(TRAVEL_S + 0.7, arrival(step) + 0.8);

const packetWidth = (text: string) => Math.round(text.length * 8.6 + 20);
const fixed = (value: number) => String(Math.round(value * 1000) / 1000);

/**
 * Starts a SMIL animation when React inserts it, after the delay in its
 * data-delay attribute. Module-level, so React calls it once per element.
 */
function startAnimation(element: SVGElement | null) {
  if (element instanceof SVGAnimationElement) element.beginElementAt(Number(element.getAttribute("data-delay") ?? "0"));
}

function renderText(txt: Txt, key: string | number) {
  return (
    <text
      key={key}
      className={`slclu-t slclu-t--${txt.ink}${txt.caps ? " slclu-t--caps" : ""}`}
      x={txt.x}
      y={txt.y}
      fontSize={txt.size}
      fontWeight={txt.bold ? 700 : undefined}
      textAnchor={txt.anchor}
    >
      {txt.text}
    </text>
  );
}

const ARIA_LABEL =
  "System overview of the Slime tutorial on a Kubernetes cluster. At the top, the KubeRay operator creates the Ray cluster and the job submitter from a RayJob, and the Dynamo operator reconciles a DynamoGraphDeployment. On the left, the Ray cluster has a single Ray head Pod, where Slime drives the reinforcement learning loop on CPU and the Megatron-LM trainer runs on one GPU. On the right, the DynamoGraphDeployment has three Pods: the Dynamo frontend, which serves POST /generate on port 8000 and routes each rollout to one engine, round-robin, and two worker Pods, each running an SGLang engine on one GPU with a Dynamo sidecar. Slime sends rollout requests as token IDs to the frontend and gets tokens and log-probabilities back. Slime controls each engine directly over HTTP on port 30000: it reads /server_info at startup, and at each weight sync it pauses each engine, has it reload the weights with /update_weights_from_disk, and resumes it. The trainer writes full weight checkpoints to the shared slime-data PVC, mounted at /data, and both engines load the updated weights from it.";

/** Where an element stands at a point in the selected path. */
type Life = "" | " is-ghost" | " is-born" | " is-born is-first" | " is-gone" | " is-dying";

export function SlimeClusterMap() {
  const [selId, setSelId] = useState<SelId | null>(null);
  const [run, setRun] = useState(0);
  const [playhead, setPlayhead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [pinnedStep, setPinnedStep] = useState<number | null>(null);
  const [hoveredStep, setHoveredStep] = useState<number | null>(null);
  const [reduceMotion, setReduceMotion] = useState(false);

  const sel = SELECTIONS.find((entry) => entry.id === selId) ?? null;
  const steps = sel?.steps ?? [];

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduceMotion(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  // A new run restarts the timer, even when it begins at the same step as the old one.
  useEffect(() => {
    if (!playing) return;
    if (playhead >= steps.length) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setPlayhead(playhead + 1), stepSeconds(steps[playhead]) * 1000);
    return () => window.clearTimeout(timer);
  }, [playing, playhead, steps, run]);

  const isolated = hoveredStep ?? pinnedStep;
  const current = playing && playhead < steps.length ? playhead : null;
  // The step whose end state the diagram shows: the isolated step, the step
  // that is playing, or the whole path once it has played.
  const at = isolated ?? current ?? steps.length;

  const lifeOf = (id: string): Life => {
    if (!sel) return "";
    const born = steps.findIndex((step) => step.creates?.includes(id));
    const dies = steps.findIndex((step) => step.deletes?.includes(id));
    if (born >= 0 && at < born) return " is-ghost";
    if (born >= 0 && at === born && current === born) {
      return steps[born].createsFirst ? " is-born is-first" : " is-born";
    }
    if (dies >= 0 && at > dies) return " is-gone";
    if (dies >= 0 && at === dies) return current === dies ? " is-dying" : " is-gone";
    return "";
  };

  const lightsNow = (id: string) => {
    const index = isolated ?? current;
    return index !== null && (steps[index]?.lights?.includes(id) ?? false);
  };

  // In focus: what the selection names and what its steps create or delete,
  // plus what each step reaches once the path gets there. Containers join
  // with what they hold, and arrows with the steps that use them.
  const reached = steps.slice(0, Math.min(at, steps.length - 1) + 1);
  const focus = new Set<string>([
    ...(sel?.focus ?? []),
    ...steps.flatMap((step) => [...(step.creates ?? []), ...(step.deletes ?? [])]),
    ...reached.flatMap((step) => step.lights ?? []),
  ]);
  for (const [container, parts] of CONTAINS) {
    if (parts.some((part) => focus.has(part))) focus.add(container);
  }
  const usedArrows = new Set(reached.flatMap((step) => (step.hops ?? []).map((hop) => hop.arrow)));

  /** Emphasis for one element: pulsing as a packet arrives, lit while its step is isolated, or blurred into the background. */
  const state = (id: string) => {
    if (!sel) return "";
    let classes = lifeOf(id);
    if (lightsNow(id)) classes += current !== null && isolated === null ? " is-pulse" : " is-lit";
    if (!focus.has(id)) classes += " is-dim";
    return classes;
  };

  const lineState = (ids: readonly ArrowId[]) => (sel && !ids.some((id) => usedArrows.has(id)) ? " is-dim" : "");

  const stepState = (index: number) => {
    if (isolated !== null) return index === isolated ? " is-active" : " is-faded";
    if (current !== null) return index === current ? " is-current" : "";
    return "";
  };

  const select = (id: SelId | null) => {
    const next = SELECTIONS.find((entry) => entry.id === id);
    const count = next?.steps.length ?? 0;
    const animate = count > 0 && !reduceMotion;
    setSelId(id);
    setPinnedStep(null);
    setHoveredStep(null);
    setRun(run + 1);
    setPlayhead(animate ? 0 : count);
    setPlaying(animate);
  };

  const replay = () => {
    setPinnedStep(null);
    setHoveredStep(null);
    setRun(run + 1);
    setPlayhead(0);
    setPlaying(true);
  };

  const stopPlaying = () => {
    setPlaying(false);
    setPlayhead(steps.length);
  };

  const isolate = (index: number | null, pin: boolean) => {
    if (playing) stopPlaying();
    if (pin) setPinnedStep(index);
    else setHoveredStep(index);
  };

  const shownSteps = steps
    .map((step, index) => ({ step, index }))
    .filter(({ index }) => current === null || index <= current);

  const packetStep = isolated ?? current;
  const looping = isolated !== null;
  const packets: readonly Hop[] =
    sel && packetStep !== null && !reduceMotion ? (steps[packetStep]?.hops ?? []) : [];
  const loopPeriod = packetStep !== null && steps[packetStep] ? loopSeconds(steps[packetStep]) : 1;
  const arrive = current !== null ? arrival(steps[current]) : 0;

  return (
    <div
      className={`slclu not-prose${sel ? ` has-sel slclu--${sel.lens}` : ""}`}
      style={{ "--slclu-travel": `${TRAVEL_S}s`, "--slclu-arrive": `${arrive}s` } as CSSProperties}
    >
      <SlimeClusterMapStyles />

      <div className="slclu-picks" role="group" aria-label="Objects to follow">
        {SELECTIONS.map((entry) => (
          <button
            key={entry.id}
            type="button"
            className={`slclu-pick slclu-pick--${entry.lens}`}
            aria-pressed={selId === entry.id}
            onClick={() => select(selId === entry.id ? null : entry.id)}
          >
            <span className="slclu-pick__icon" aria-hidden="true">
              ▶
            </span>
            {entry.label}
          </button>
        ))}
        <span className="slclu-picks__hint">Play what happens after you apply each one.</span>
      </div>

      <div className="slclu-stage">
        <svg className="slclu-svg" viewBox="24 110 1352 904" role="img" aria-label={ARIA_LABEL}>
          <rect className="slclu-frame" x={32} y={118} width={1336} height={888} rx={18} />
          {renderText({ text: "KUBERNETES CLUSTER", x: 60, y: 151, size: 15, ink: "muted", bold: true, caps: true }, "k8s")}
          {renderText(
            { text: "1 training GPU + 2 inference GPUs", x: 1336, y: 151, size: 16, ink: "muted", anchor: "end" },
            "gpus",
          )}
          {renderText(
            { text: "LIFECYCLE & ORCHESTRATION", x: 64, y: 184, size: 14, ink: "muted", bold: true, caps: true },
            "lifecycle",
          )}

          {CARDS.map((card) => (
            <g key={card.id} className={`slclu-card slclu-card--${card.kind} slclu-own--${card.owner}${state(card.id)}`}>
              {card.title ? <title>{card.title}</title> : null}
              <rect
                className="slclu-card__halo"
                x={card.box.x}
                y={card.box.y}
                width={card.box.w}
                height={card.box.h}
                rx={card.rx}
              />
              <rect
                className="slclu-card__bg"
                x={card.box.x}
                y={card.box.y}
                width={card.box.w}
                height={card.box.h}
                rx={card.rx}
              />
              {card.accent ? (
                <rect
                  className="slclu-card__accent"
                  x={card.accent.x}
                  y={card.accent.y}
                  width={card.accent.w}
                  height={card.accent.h}
                  rx={3}
                />
              ) : null}
              {card.tag ? (
                <g className="slclu-tag">
                  <rect x={card.tag.x} y={card.tag.y} width={card.tag.w} height={25} rx={6} />
                  <text x={card.tag.x + card.tag.w / 2} y={card.tag.y + 17.5} fontSize={14} textAnchor="middle">
                    {card.tag.text}
                  </text>
                </g>
              ) : null}
              {card.texts.map((txt, index) => renderText(txt, index))}
            </g>
          ))}

          {OBJECTS.map((object) => (
            <g key={object.id} className={`slclu-object slclu-own--${object.owner}${state(object.id)}`}>
              <title>{object.title}</title>
              <rect x={object.box.x} y={object.box.y} width={object.box.w} height={object.box.h} rx={6} />
              <text
                x={object.box.x + object.box.w / 2}
                y={object.box.y + 17.5}
                fontSize={14}
                fontWeight={700}
                textAnchor="middle"
              >
                {object.text}
              </text>
            </g>
          ))}

          <g className="slclu-lines">
            {(Object.keys(ARROWS) as ArrowId[]).map((id) => (
              <g
                key={id}
                className={`slclu-line slclu-line--${ARROWS[id].tone} slclu-line--${ARROWS[id].kind}${lineState([id])}`}
              >
                <path className="slclu-line__shaft" d={DRAWN[id].d} />
                {DRAWN[id].heads.map((d) => (
                  <path key={d} className="slclu-line__head" d={d} />
                ))}
              </g>
            ))}
            {LINE_LABELS.map((label) => (
              <g key={label.arrows.join("-")} className={`slclu-line-label${lineState(label.arrows)}`}>
                {label.texts.map((txt, index) => renderText(txt, index))}
              </g>
            ))}
          </g>

          {sel ? (
            <g key={`${sel.id}-${run}`} className="slclu-flow" aria-hidden="true">
              {shownSteps.map(({ step, index }) => (
                <g key={index} className={`slclu-flow__step${stepState(index)}`}>
                  {(step.hops ?? []).map((hop, hopIndex) => {
                    const spec = ARROWS[hop.arrow];
                    return (
                      <g
                        key={hopIndex}
                        className={`slclu-hop slclu-hop--${spec.tone} slclu-hop--${spec.kind}`}
                        style={{ "--slclu-at": `${hop.at ?? 0}s` } as CSSProperties}
                      >
                        <path
                          className="slclu-hop__shaft"
                          d={DRAWN[hop.arrow].d}
                          pathLength={spec.kind === "data" ? 1 : undefined}
                        />
                        {DRAWN[hop.arrow].heads.map((d) => (
                          <path key={d} className="slclu-hop__head" d={d} />
                        ))}
                      </g>
                    );
                  })}
                </g>
              ))}
              {shownSteps.map(({ step, index }) => (
                <g key={`mark-${index}`} className={`slclu-flow__mark${stepState(index)}`}>
                  {[step.badge, ...(step.also ?? [])].map(([x, y]) => (
                    <g key={`${x},${y}`} className="slclu-badge">
                      <circle cx={x} cy={y} r={14} />
                      <text x={x} y={y + 5.5} textAnchor="middle">
                        {index + 1}
                      </text>
                    </g>
                  ))}
                </g>
              ))}
              {packets.map((hop, index) => {
                const tone = ARROWS[hop.arrow].tone;
                const width = hop.label ? packetWidth(hop.label) : 0;
                const start = hop.at ?? 0;
                const from = start / loopPeriod;
                const to = (start + TRAVEL_S) / loopPeriod;
                return (
                  <g
                    key={`${run}-${packetStep}-${looping ? "loop" : "once"}-${index}`}
                    className={`slclu-packet slclu-packet--${tone}${looping ? " slclu-packet--loop" : " slclu-packet--once"}`}
                    style={looping ? undefined : { animationDelay: `${start}s` }}
                  >
                    {hop.label ? (
                      <>
                        <rect x={-width / 2} y={-12} width={width} height={24} rx={12} />
                        <text x={0} y={5} textAnchor="middle">
                          {hop.label}
                        </text>
                      </>
                    ) : (
                      <circle r={7} />
                    )}
                    {looping ? (
                      <>
                        <animateMotion
                          ref={startAnimation}
                          begin="indefinite"
                          dur={`${fixed(loopPeriod)}s`}
                          repeatCount="indefinite"
                          path={DRAWN[hop.arrow].motion}
                          keyPoints={hop.reverse ? "1;1;0;0" : "0;0;1;1"}
                          keyTimes={`0;${fixed(from)};${fixed(to)};1`}
                          calcMode="linear"
                        />
                        <animate
                          ref={startAnimation}
                          attributeName="opacity"
                          begin="indefinite"
                          dur={`${fixed(loopPeriod)}s`}
                          repeatCount="indefinite"
                          values="0;0;1;1;0;0"
                          keyTimes={`0;${fixed(from)};${fixed(from + 0.03)};${fixed(to)};${fixed(Math.min(to + 0.06, 0.99))};1`}
                        />
                      </>
                    ) : (
                      <animateMotion
                        ref={startAnimation}
                        data-delay={start}
                        begin="indefinite"
                        dur={`${TRAVEL_S}s`}
                        fill="freeze"
                        path={DRAWN[hop.arrow].motion}
                        keyPoints={hop.reverse ? "1;0" : "0;1"}
                        keyTimes="0;1"
                        calcMode="linear"
                      />
                    )}
                  </g>
                );
              })}
            </g>
          ) : null}
        </svg>
      </div>

      <div className="slclu-legend">
        <span>
          <i className="slclu-key slclu-key--dynamo" aria-hidden="true" /> Dynamo
        </span>
        <span>
          <i className="slclu-key slclu-key--slime" aria-hidden="true" /> Slime
        </span>
        <span>
          <i className="slclu-key slclu-key--kuberay" aria-hidden="true" /> KubeRay and Ray
        </span>
        <span>
          <svg className="slclu-key-line slclu-key-line--green" viewBox="0 0 24 10" aria-hidden="true">
            <path d="M1 5H22M17 1.5L22 5L17 8.5" />
          </svg>
          Generation / response
        </span>
        <span>
          <svg className="slclu-key-line slclu-key-line--amber slclu-key-line--dashed" viewBox="0 0 24 10" aria-hidden="true">
            <path d="M1 5H22M17 1.5L22 5L17 8.5" />
          </svg>
          Engine control
        </span>
        <span>
          <svg className="slclu-key-line slclu-key-line--dashed" viewBox="0 0 24 10" aria-hidden="true">
            <path d="M1 5H22M17 1.5L22 5L17 8.5" />
          </svg>
          Lifecycle management
        </span>
      </div>

      <div className={`slclu-panel${sel ? "" : " is-idle"}`}>
        <div className="slclu-panel__head">
          <div aria-live="polite">
            {sel ? (
              <>
                <p className="slclu-panel__title">
                  <span className="slclu-panel__group">{sel.group}</span>
                  {sel.label}
                </p>
                <p className="slclu-panel__text">{sel.tip}</p>
              </>
            ) : null}
          </div>
          {sel && !reduceMotion ? (
            <button
              type="button"
              className="slclu-replay"
              onClick={playing ? stopPlaying : replay}
              aria-label={playing ? "Show every step now" : "Play the path again"}
            >
              <span aria-hidden="true">{playing ? "⇥" : "↺"}</span> {playing ? "Skip" : "Replay"}
            </button>
          ) : null}
        </div>
        {sel ? (
          <ol className="slclu-steps" onMouseLeave={() => setHoveredStep(null)}>
            {steps.map((step, index) => (
              <li key={index}>
                <button
                  type="button"
                  className={`slclu-step${stepState(index)}${current !== null && index > current ? " is-upcoming" : ""}`}
                  aria-pressed={pinnedStep === index}
                  aria-current={current === index ? "step" : undefined}
                  onMouseEnter={() => isolate(index, false)}
                  onFocus={() => isolate(index, false)}
                  onBlur={() => setHoveredStep(null)}
                  onClick={() => isolate(pinnedStep === index ? null : index, true)}
                >
                  <span className="slclu-step__num" aria-hidden="true">
                    {index + 1}
                  </span>
                  <span>{step.text}</span>
                </button>
              </li>
            ))}
          </ol>
        ) : null}
      </div>
    </div>
  );
}

export default SlimeClusterMap;
