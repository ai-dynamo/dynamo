/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * NemoRLRound — who owns each part of the NeMo RL integration, and one GRPO
 * training step of the NeMo RL tutorial's run, played stage by stage.
 *
 * The top row has one card per owner: Dynamo routes the rollouts, NeMo RL
 * runs the training loop, and Ray runs NeMo RL's parts as Ray actors.
 * Hovering a card highlights that owner's parts in the diagram below it. The
 * run inside Ray is the same on Kubernetes, Slurm, and one machine, so the
 * widget names no platform.
 *
 * The diagram plays one training step on demand, in five stages: rollouts
 * through the frontend's KV router, answers back, scoring, training, and the
 * NCCL weight sync that resets the engines' prefix caches. It never
 * autoplays, stops after each step, pauses when the tab is hidden, and draws
 * no moving packets for readers who prefer reduced motion. In the real run,
 * rollouts and training overlap: the engines generate the next batch while
 * the trainer trains (lag=1). The animation plays the stages one at a time,
 * and its texts say which batch each stage works on.
 *
 * Keep these in step with the tutorial pages: 25 steps; 32 problems x 16
 * answers = 512 requests per batch; the trainer on GPU 0 and the engines on
 * GPU 1 and GPU 2; the 2 cached blocks that every prompt shares
 * (overlap_blocks=2); about 30 s per step (the first about 46 s), about 16 s
 * of log-probabilities and 14 s of training; a 0.1 s NCCL sync; and
 * MEAN_REWARD, the mean reward of each step from the run's step_metrics.
 * SPLIT, the cache contents, and the score dots are illustrative.
 *
 * WHY "use client": it keeps playback state, runs a timer, and starts SVG
 * animations from refs. Only effects, refs, and event handlers touch window
 * or document, so the server renders the idle step.
 *
 * The CSS lives in NemoRLRoundStyles.tsx, where check_style_components.py
 * guards it. The page-usage example is in README.md.
 */
"use client";

import { type CSSProperties, type ReactNode, useEffect, useState } from "react";

import { NemoRLRoundStyles } from "./NemoRLRoundStyles";

type Owner = "dynamo" | "nemorl" | "ray";
type NodeId = "controller" | "env" | "trainer" | "frontend" | "nats" | "etcd" | "engine0" | "engine1";
type WireId = "rollouts" | "route0" | "route1" | "kv0" | "kv1" | "events" | "score" | "batch" | "nccl0" | "nccl1";
type StageId = "rollouts" | "answers" | "score" | "train" | "sync";
type Tone = "green" | "amber";
type Point = readonly [number, number];

/** The run trains 25 steps (grpo.max_num_steps=25). */
const STEPS = 25;

/** The mean reward of each of the run's 25 steps: 'reward' in each step's step_metrics log line. */
const MEAN_REWARD = [
  0.072, 0.088, 0.08, 0.081, 0.066, 0.049, 0.083, 0.051, 0.119, 0.145, 0.26, 0.157, 0.146, 0.176, 0.152, 0.242, 0.328,
  0.285, 0.343, 0.182, 0.164, 0.238, 0.338, 0.191, 0.305,
] as const;

/** Answers per problem (num_generations_per_prompt). */
const ANSWERS = 16;

/**
 * Illustrative: how many of one problem's 16 answers the KV router sends to
 * engine 0 in each step. The run split them across both engines.
 */
const SPLIT = [9, 7, 8, 10, 7, 9, 8, 6, 9, 8, 7, 10, 8, 9, 7, 8, 9, 6, 8, 10, 7, 9, 8, 7, 9] as const;

/** The order in which the score dots turn to 1, rotated each step. Illustrative. */
const DOT_ORDER = [3, 11, 6, 14, 0, 9, 13, 4, 1, 15, 7, 10, 2, 12, 5, 8] as const;

/** Packet speeds, in viewBox units per second, and the shortest trip on a short wire. */
const SPEED = 190;
const WEIGHT_SPEED = 520;
const MIN_TRIP_S = 0.45;

/** When the weight packets leave the trainer during the weight sync, in seconds. */
const SYNC_DEPARTS_S = 0.6;

/**
 * Time on the Train stage while playing, split in the run's proportions:
 * about 16 s of log-probabilities, then about 14 s of training.
 */
const TRAIN_MS = 5600;
const LOGPROB_S = (TRAIN_MS / 1000) * (16 / 30);
const UPDATE_S = (TRAIN_MS / 1000) * (14 / 30);

const OWNER_NAMES: Record<Owner, string> = {
  dynamo: "Dynamo",
  nemorl: "NeMo RL",
  ray: "Ray",
};

const OWNERS: ReadonlyArray<{
  id: Owner;
  num: string;
  role: string;
  text: string;
  flow: readonly [string, string, string];
}> = [
  {
    id: "dynamo",
    num: "01",
    role: "Routes the rollouts",
    text: "The NeMo RL driver starts the Dynamo frontend with its KV router, plus etcd, where the engines register, and NATS, which carries their KV-cache events. Every text rollout request goes through the frontend, which picks an engine for it.",
    flow: ["Frontend", "⇉", "2 engines"],
  },
  {
    id: "nemorl",
    num: "02",
    role: "Runs the training loop",
    text: "NeMo RL starts two vLLM engines and runs the GRPO loop in its SingleController, which sends the rollouts, has the math environment score the answers, trains with Megatron Core, and copies the new weights into the engines.",
    flow: ["Megatron Core", "⇄", "vLLM"],
  },
  {
    id: "ray",
    num: "03",
    role: "Runs the processes",
    text: "Ray runs each NeMo RL part as a Ray actor in one Ray cluster, on CPUs or a GPU. The driver's Dynamo services run beside them as ordinary processes, outside Ray.",
    flow: ["Driver", "→", "Ray actors"],
  },
];

type NodeSpec = {
  id: NodeId;
  owner: Owner;
  /** NeMo RL's parts are Ray actors. The Dynamo services are the driver's own processes. */
  actor: boolean;
  /** Green for inference and Dynamo, amber for training and NeMo RL's loop. */
  tone: Tone;
  x: number;
  y: number;
  w: number;
  h: number;
  title: string;
  /** What the part computes on. */
  chip: string;
  /** The box's native tooltip. */
  tip: string;
};

const NODES: readonly NodeSpec[] = [
  {
    id: "controller",
    owner: "nemorl",
    actor: true,
    tone: "amber",
    x: 24,
    y: 56,
    w: 230,
    h: 78,
    title: "SingleController",
    chip: "CPU",
    tip: "NeMo RL's SingleController, a Ray actor on CPU. Its rollout pump keeps the engines generating while its train pump trains, over a buffer of scored answers.",
  },
  {
    id: "env",
    owner: "nemorl",
    actor: true,
    tone: "amber",
    x: 24,
    y: 178,
    w: 196,
    h: 78,
    title: "Math environment",
    chip: "CPU",
    tip: "NeMo RL's math environment: 8 Ray actors on CPU that check each answer against the reference answer.",
  },
  {
    id: "trainer",
    owner: "nemorl",
    actor: true,
    tone: "amber",
    x: 24,
    y: 330,
    w: 230,
    h: 84,
    title: "Megatron Core",
    chip: "GPU 0",
    tip: "The Megatron Core trainer, a Ray actor on GPU 0.",
  },
  {
    id: "frontend",
    owner: "dynamo",
    actor: false,
    tone: "green",
    x: 318,
    y: 56,
    w: 170,
    h: 78,
    title: "Frontend",
    chip: "CPU",
    tip: "The Dynamo frontend, which the NeMo RL driver runs with --router-mode kv. Its KV router picks an engine for each rollout request.",
  },
  {
    id: "nats",
    owner: "dynamo",
    actor: false,
    tone: "green",
    x: 540,
    y: 190,
    w: 106,
    h: 50,
    title: "NATS",
    chip: "CPU",
    tip: "NATS carries the engines' KV-cache events to the router. The NeMo RL driver starts it.",
  },
  {
    id: "etcd",
    owner: "dynamo",
    actor: false,
    tone: "green",
    x: 658,
    y: 190,
    w: 106,
    h: 50,
    title: "etcd",
    chip: "CPU",
    tip: "etcd, where each engine registers with the frontend at startup. The NeMo RL driver starts it.",
  },
  {
    id: "engine0",
    owner: "nemorl",
    actor: true,
    tone: "green",
    x: 540,
    y: 56,
    w: 224,
    h: 96,
    title: "vLLM engine 0",
    chip: "GPU 1",
    tip: "A vLLM engine, a Ray actor on GPU 1 that NeMo RL starts. Dynamo code in the engine registers it with the frontend and publishes its KV-cache events.",
  },
  {
    id: "engine1",
    owner: "nemorl",
    actor: true,
    tone: "green",
    x: 540,
    y: 278,
    w: 224,
    h: 96,
    title: "vLLM engine 1",
    chip: "GPU 2",
    tip: "A vLLM engine, a Ray actor on GPU 2 that NeMo RL starts. Dynamo code in the engine registers it with the frontend and publishes its KV-cache events.",
  },
];

type WireLabel = { text: string; x: number; y: number; anchor: "start" | "middle" };

const WIRE_SPECS: ReadonlyArray<{
  id: WireId;
  points: readonly Point[];
  tone: Tone;
  dashed?: boolean;
  label?: WireLabel;
}> = [
  {
    id: "rollouts",
    points: [
      [254, 84],
      [318, 84],
    ],
    tone: "green",
    label: { text: "rollouts", x: 286, y: 75, anchor: "middle" },
  },
  {
    id: "route0",
    points: [
      [488, 84],
      [540, 84],
    ],
    tone: "green",
  },
  {
    id: "route1",
    points: [
      [420, 134],
      [420, 326],
      [540, 326],
    ],
    tone: "green",
  },
  {
    id: "kv0",
    points: [
      [593, 152],
      [593, 190],
    ],
    tone: "green",
    dashed: true,
  },
  {
    id: "kv1",
    points: [
      [593, 278],
      [593, 240],
    ],
    tone: "green",
    dashed: true,
  },
  {
    id: "events",
    points: [
      [540, 215],
      [452, 215],
      [452, 134],
    ],
    tone: "green",
    dashed: true,
    label: { text: "KV events", x: 496, y: 207, anchor: "middle" },
  },
  {
    id: "score",
    points: [
      [80, 134],
      [80, 178],
    ],
    tone: "amber",
    label: { text: "answers, rewards", x: 90, y: 160, anchor: "start" },
  },
  {
    id: "batch",
    points: [
      [236, 134],
      [236, 330],
    ],
    tone: "amber",
    label: { text: "scored batch", x: 246, y: 300, anchor: "start" },
  },
  {
    id: "nccl0",
    points: [
      [254, 398],
      [778, 398],
      [778, 104],
      [764, 104],
    ],
    tone: "amber",
  },
  {
    id: "nccl1",
    points: [
      [254, 398],
      [778, 398],
      [778, 326],
      [764, 326],
    ],
    tone: "amber",
    label: { text: "new weights · NCCL", x: 404, y: 390, anchor: "middle" },
  },
];

const round1 = (n: number) => Math.round(n * 10) / 10;
const fixed = (n: number) => String(Math.round(n * 1000) / 1000);

/** A path that stops short of its last point, an arrowhead whose tip is that point, and the full path for packets. */
function wireGeometry(points: readonly Point[]) {
  const [x2, y2] = points[points.length - 1];
  const [x1, y1] = points[points.length - 2];
  const last = Math.hypot(x2 - x1, y2 - y1);
  const ux = (x2 - x1) / last;
  const uy = (y2 - y1) / last;
  const trimmed = [...points.slice(0, -1), [x2 - ux * 5, y2 - uy * 5] as const];
  const d = trimmed.map(([x, y], i) => `${i ? "L" : "M"}${round1(x)} ${round1(y)}`).join(" ");
  const motion = points.map(([x, y], i) => `${i ? "L" : "M"}${x} ${y}`).join(" ");
  // Labeled packets stop short of the tip, so the label stays outside the box it enters.
  const short = [...points.slice(0, -1), [x2 - ux * 8, y2 - uy * 8] as const];
  const motionShort = short.map(([x, y], i) => `${i ? "L" : "M"}${round1(x)} ${round1(y)}`).join(" ");
  const size = 9;
  const bx = x2 - ux * size;
  const by = y2 - uy * size;
  const px = -uy * size * 0.5;
  const py = ux * size * 0.5;
  const head = [
    [x2, y2],
    [bx + px, by + py],
    [bx - px, by - py],
  ]
    .map(([x, y]) => `${round1(x)},${round1(y)}`)
    .join(" ");
  let length = 0;
  for (let i = 1; i < points.length; i++) {
    length += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return { d, head, motion, motionShort, length };
}

const WIRES = WIRE_SPECS.map((spec) => ({ ...spec, ...wireGeometry(spec.points) }));
const WIRE_BY_ID = Object.fromEntries(WIRES.map((wire) => [wire.id, wire])) as Record<WireId, (typeof WIRES)[number]>;

/** Seconds for a packet of this kind to cross a wire. */
const tripSeconds = (wire: WireId, kind: PacketKind) =>
  Math.max(MIN_TRIP_S, WIRE_BY_ID[wire].length / (kind === "weights" ? WEIGHT_SPEED : SPEED));

/** When the new weights reach each engine during the weight sync. */
const SYNC_ARRIVES_S: readonly number[] = [
  SYNC_DEPARTS_S + tripSeconds("nccl0", "weights"),
  SYNC_DEPARTS_S + tripSeconds("nccl1", "weights"),
];

type PacketKind = "request" | "return" | "event" | "amber" | "reward" | "weights";

/**
 * One stream of packets on one wire, starting `at` seconds into the stage. A
 * stream sends a packet about every `every` seconds until the stage ends; a
 * `once` packet travels one time.
 */
type Hop = { wire: WireId; kind: PacketKind; reverse?: boolean; at: number; every?: number; once?: boolean };

const STAGES: ReadonlyArray<{
  id: StageId;
  label: string;
  /** Time on the stage while playing. */
  ms: number;
  owners: readonly Owner[];
  nodes: readonly NodeId[];
  wires: readonly WireId[];
  hops: readonly Hop[];
  text: (step: number) => ReactNode;
}> = [
  {
    id: "rollouts",
    label: "Rollouts",
    ms: 5200,
    owners: ["nemorl", "dynamo"],
    nodes: ["controller", "frontend", "engine0", "engine1", "nats"],
    wires: ["rollouts", "route0", "route1", "kv0", "kv1", "events"],
    hops: [
      { wire: "rollouts", kind: "request", at: 0 },
      { wire: "route0", kind: "request", at: 0.45 },
      { wire: "route1", kind: "request", at: 0.6 },
      { wire: "kv0", kind: "event", at: 1.4, every: 1.1 },
      { wire: "kv1", kind: "event", at: 2.5, every: 1.1 },
      { wire: "events", kind: "event", at: 1.9, every: 0.9 },
    ],
    text: (step) => (
      <>
        The SingleController sends the Dynamo frontend {step === 1 ? "the first" : "the next"} batch of rollout
        requests, one per answer to generate, as token IDs: 16 answers to each of 32 problems, 512 requests. Every
        prompt starts with the same chat template and instructions, 2 KV-cache blocks that both engines hold. A
        problem&apos;s 16 requests arrive at once, before either engine has cached the rest of its prompt, so the KV
        router mostly balances the load, and the answers split across both engines. The engines report what they cache
        as KV events, through NATS.
      </>
    ),
  },
  {
    id: "answers",
    label: "Answers return",
    ms: 3800,
    owners: ["dynamo", "nemorl"],
    nodes: ["controller", "frontend", "engine0", "engine1"],
    wires: ["rollouts", "route0", "route1"],
    hops: [
      { wire: "route0", kind: "return", reverse: true, at: 0 },
      { wire: "route1", kind: "return", reverse: true, at: 0.1 },
      { wire: "rollouts", kind: "return", reverse: true, at: 0.5 },
    ],
    text: (step) => (
      <>
        Each engine generates with weights v{step - 1}
        {step === 1 ? " (the model's starting weights)" : ""}, up to 512 tokens for a prompt and its answer together,
        and streams the tokens back through the frontend to the SingleController, each with its log-probability: how
        likely the model found that token. NeMo RL later compares these with the trainer&apos;s own log-probabilities
        for the same tokens (<code>gen_kl_error</code> in the log).
      </>
    ),
  },
  {
    id: "score",
    label: "Score",
    ms: 3800,
    owners: ["nemorl"],
    nodes: ["controller", "env"],
    wires: ["score"],
    hops: [
      { wire: "score", kind: "amber", at: 0 },
      { wire: "score", kind: "reward", reverse: true, at: 0.5 },
    ],
    text: () => (
      <>
        The math environment&apos;s 8 workers score each answer: 1 when the answer in its <code>{"\\boxed{}"}</code>{" "}
        matches the reference answer, 0 otherwise. The dots show one problem&apos;s 16 answers. GRPO compares the 16
        answers to each problem: it makes the above-average ones more likely and the rest less likely.
      </>
    ),
  },
  {
    id: "train",
    label: "Train",
    ms: TRAIN_MS,
    owners: ["nemorl", "dynamo"],
    nodes: ["controller", "trainer", "frontend", "engine0", "engine1", "nats"],
    wires: ["batch", "rollouts", "route0", "route1", "kv0", "kv1", "events"],
    hops: [
      { wire: "batch", kind: "amber", at: 0, every: 0.35 },
      { wire: "rollouts", kind: "request", at: 0.7 },
      { wire: "route0", kind: "request", at: 1.15 },
      { wire: "route1", kind: "request", at: 1.3 },
      { wire: "kv0", kind: "event", at: 2.2, every: 1.4 },
      { wire: "kv1", kind: "event", at: 2.9, every: 1.4 },
      { wire: "events", kind: "event", at: 2.6, every: 1.2 },
    ],
    text: (step) => (
      <>
        {step === 1 ? (
          <>The trainer gets step 1&apos;s batch, the answers above. Step 1 had to wait for it (</>
        ) : (
          <>
            The trainer gets step {step}&apos;s batch of scored answers, which the engines generated during step{" "}
            {step - 1} with weights v{step - 2}, one update behind the trainer (
          </>
        )}
        <code>lag={step === 1 ? 0 : 1}</code>). On GPU 0, it computes the answers&apos; log-probabilities with the
        current weights and with the original model&apos;s (about 16 s), then trains (about 14 s).{" "}
        {step < STEPS ? (
          <>
            Meanwhile the engines generate step {step + 1}&apos;s batch with weights v{step - 1}, so steps don&apos;t
            wait for rollouts.
          </>
        ) : (
          <>Meanwhile the engines generate one more batch, which no step uses: the run stops after step {STEPS}.</>
        )}
      </>
    ),
  },
  {
    id: "sync",
    label: "Weight sync",
    ms: 4400,
    owners: ["nemorl"],
    nodes: ["controller", "trainer", "engine0", "engine1"],
    wires: ["nccl0", "nccl1"],
    hops: [
      { wire: "nccl0", kind: "weights", at: SYNC_DEPARTS_S, once: true },
      { wire: "nccl1", kind: "weights", at: SYNC_DEPARTS_S, once: true },
    ],
    text: (step) => (
      <>
        NeMo RL pauses generation and broadcasts the new weights, v{step}, from the trainer&apos;s GPU to both engines
        over NCCL, GPU to GPU, in about 0.1 s. The engines reset their prefix caches, so the KV-cache grids empty: the
        cached blocks were computed with the old weights. Then generation resumes.
      </>
    ),
  },
];

/** Starts a SMIL animation when React inserts it, after the delay in its data-delay attribute. */
function startAnimation(element: SVGElement | null) {
  if (element instanceof SVGAnimationElement) element.beginElementAt(Number(element.getAttribute("data-delay") ?? "0"));
}

const chipWidth = (text: string) => Math.round(text.length * 6.3 + 16);
const hwWidth = (text: string) => (text.length > 3 ? 40 : 30);

/** The KV-cache grid: 4 x 2 blocks, of which the first 2 are the prompt start that every request shares. */
const CELLS = 8;
const SHARED = 2;
const CELL = 11;
const CELL_GAP = 3;

/** When each cache block fills during the Rollouts stage, in seconds. */
const fillDelay = (engine: number, cell: number) => {
  const first = engine === 0 ? 0.9 : 1.75;
  return cell < SHARED ? first + cell * 0.12 : first + 0.5 + (cell - SHARED) * (engine === 0 ? 0.55 : 0.48);
};

const ARIA_LABEL =
  "One Ray cluster runs every part of the run. NeMo RL's SingleController on CPU sends rollout requests to the Dynamo frontend, whose KV router sends each request to vLLM engine 0 on GPU 1 or vLLM engine 1 on GPU 2. Each engine has a KV cache and publishes KV-cache events through NATS to the router; etcd holds the engines' registrations. The SingleController sends the answers to NeMo RL's math environment on CPU for scoring, and the scored batch to the Megatron Core trainer on GPU 0. The trainer sends new weights to both engines over NCCL.";

export function NemoRLRound() {
  const [step, setStep] = useState(1);
  // -1 before the step starts, 0..4 on a stage, STAGES.length once the step is done.
  const [phase, setPhase] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [focus, setFocus] = useState<Owner | null>(null);
  const [run, setRun] = useState(0);
  const [reduceMotion, setReduceMotion] = useState(false);

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduceMotion(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (phase >= STAGES.length) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setPhase(phase + 1), STAGES[phase].ms);
    return () => window.clearTimeout(timer);
  }, [playing, phase]);

  useEffect(() => {
    if (!playing) return;
    const pauseWhenHidden = () => {
      if (document.hidden) setPlaying(false);
    };
    document.addEventListener("visibilitychange", pauseWhenHidden);
    return () => document.removeEventListener("visibilitychange", pauseWhenHidden);
  }, [playing]);

  const stage = phase >= 0 && phase < STAGES.length ? STAGES[phase] : null;
  const done = phase >= STAGES.length;
  const lastStep = step >= STEPS;
  const reward = MEAN_REWARD[step - 1];

  const play = () => {
    if (playing) {
      setPlaying(false);
    } else if (done && lastStep) {
      setStep(1);
      setPhase(-1);
    } else if (done) {
      setStep(step + 1);
      setPhase(0);
      setRun(run + 1);
      setPlaying(true);
    } else {
      if (phase < 0) {
        setPhase(0);
        setRun(run + 1);
      }
      setPlaying(true);
    }
  };

  const goTo = (index: number) => {
    setPlaying(false);
    setPhase(index);
    setRun(run + 1);
  };

  const playLabel = playing
    ? "Pause"
    : done
      ? lastStep
        ? "Start over"
        : `Play step ${step + 1}`
      : phase >= 0
        ? "Play from here"
        : `Play step ${step}`;
  const playIcon = playing ? "❚❚" : done && lastStep ? "↺" : "▶";

  let title: ReactNode;
  let text: ReactNode;
  if (stage) {
    title = `${phase + 1}. ${stage.label}`;
    text = stage.text(step);
  } else if (done) {
    title = lastStep ? `Step ${step} done: the run is over` : `Step ${step} done`;
    text = lastStep ? (
      <>
        The mean reward rose from about 0.08 in the first 3 steps to about 0.28 in the last 3, with large swings between
        steps. After step {STEPS}, the NeMo RL driver stops the frontend, NATS, and etcd.
      </>
    ) : (
      <>
        Step {step}&apos;s mean reward was {reward.toFixed(3)}: the average score of the answers it trained on. Both
        engines now generate with weights v{step}. Play step {step + 1}, or pick a stage to replay this one.
      </>
    );
  } else {
    title = "Follow one training step";
    text = (
      <>
        Press Play to follow step {step} of the tutorial&apos;s run through these parts, or pick a stage. Each step is
        one round of the loop: generate answers, score them, train, and copy the new weights into the engines.
      </>
    );
  }

  const owns = (owner: Owner, node: NodeSpec) => (owner === "ray" ? node.actor : node.owner === owner);

  const nodeState = (node: NodeSpec) => {
    if (focus) return owns(focus, node) ? " is-focus" : " is-dim";
    if (!stage) return "";
    return stage.nodes.includes(node.id) ? " is-active" : " is-dim";
  };

  const wireState = (id: WireId) => {
    if (focus) return " is-quiet";
    if (!stage) return "";
    return stage.wires.includes(id) ? " is-active" : " is-quiet";
  };

  const syncing = stage?.id === "sync";
  // The engines hold v(step - 1) until the weight sync at the end of the step.
  // Each engine's cache fills during Rollouts. During the sync, each engine
  // shows "loading" until its new weights arrive, empties its cache, then
  // switches to the new weights and resumes. With reduced motion, the sync
  // shows the engines loading, with their caches already empty.
  const animateSync = syncing && !reduceMotion;
  const version = syncing ? `loading v${step}` : `weights v${done ? step : step - 1}`;
  const cacheHeld = phase >= 0 && (phase < STAGES.length - 1 || animateSync);
  const filling = stage?.id === "rollouts" && !reduceMotion;
  const showDots = stage?.id === "score" || stage?.id === "train";
  const hits = Math.max(1, Math.round(ANSWERS * reward));
  const hitSet = new Set<number>(Array.from({ length: hits }, (_, index) => DOT_ORDER[(index + step * 5) % ANSWERS]));
  const toEngine0 = SPLIT[step - 1];

  const engineLine = (engine: number) => {
    if (phase >= 0 && phase <= 2) {
      return engine === 0 ? `${toEngine0} of one problem's 16 answers` : `the other ${ANSWERS - toEngine0} of those 16`;
    }
    if (stage?.id === "train") return lastStep ? "generating one more batch" : "generating the next batch";
    if (syncing) return "paused for the weight update";
    if (done) return lastStep ? "stopped: the run is over" : `resumed with weights v${step}`;
    return "generates the rollouts";
  };

  const subLines = (node: NodeSpec): readonly string[] => {
    switch (node.id) {
      case "controller":
        return ["runs the GRPO loop", "rollout pump · train pump"];
      case "env":
        return ["8 workers · checks \\boxed{}"];
      case "trainer":
        if (stage?.id === "train") return ["busy: log-probs, then training"];
        if (syncing) return [`sends weights v${step}`];
        if (done) return [`holds weights v${step}`];
        return ["the trainer"];
      case "frontend":
        return ["Dynamo · KV router", stage?.id === "rollouts" ? "2 blocks cached on both" : "one engine per request"];
      case "nats":
        return ["KV events"];
      case "etcd":
        return ["registry"];
      case "engine0":
        return animateSync ? [] : [engineLine(0)];
      case "engine1":
        return animateSync ? [] : [engineLine(1)];
    }
  };

  const batchLabel =
    stage?.id === "train" ? `step ${step}'s batch · lag=${step === 1 ? 0 : 1}` : (WIRE_BY_ID.batch.label?.text ?? "");

  // Packets: every hop of the stage as a stream, unless a card is in focus or motion is reduced.
  const packets =
    stage && !focus && !reduceMotion
      ? stage.hops.flatMap((hop, hopIndex) => {
          const trip = tripSeconds(hop.wire, hop.kind);
          const count = hop.once ? 1 : Math.max(1, Math.round(trip / (hop.every ?? 0.55)));
          return Array.from({ length: count }, (_, index) => ({
            ...hop,
            key: `${run}-${phase}-${hopIndex}-${index}`,
            begin: hop.at + (index * trip) / count,
            trip,
          }));
        })
      : [];

  /** When an engine switches to the new weights during the sync: just after they arrive. */
  const swapAt = (engine: number): CSSProperties => ({ animationDelay: `${fixed(SYNC_ARRIVES_S[engine] + 0.3)}s` });

  const versionChip = (node: NodeSpec, text: string, extra: string, style?: CSSProperties) => (
    <g className={`nrrd-version${extra}`} style={style}>
      <rect x={node.x + 12} y={node.y + 54} width={chipWidth(text) - 4} height={18} rx={9} />
      <text x={node.x + 19} y={node.y + 66.5}>
        {text}
      </text>
    </g>
  );

  return (
    <div className={`nrrd not-prose${focus ? ` has-focus nrrd--focus-${focus}` : ""}`}>
      <NemoRLRoundStyles />

      <div className="nrrd-owners">
        {OWNERS.map((owner) => (
          <article
            key={owner.id}
            className={`nrrd-owner nrrd-owner--${owner.id}`}
            onMouseEnter={() => setFocus(owner.id)}
            onMouseLeave={() => setFocus(null)}
          >
            <p className="nrrd-owner__eyebrow">
              <span className="nrrd-owner__num">{owner.num}</span>
              {owner.role}
            </p>
            <h3 className="nrrd-owner__name">{OWNER_NAMES[owner.id]}</h3>
            <p className="nrrd-owner__text">{owner.text}</p>
            <div className="nrrd-flow">
              <span>{owner.flow[0]}</span>
              <b aria-hidden="true">{owner.flow[1]}</b>
              <span>{owner.flow[2]}</span>
            </div>
          </article>
        ))}
      </div>
      <p className="nrrd-caption">
        Rollouts go through the Dynamo frontend. The new weights go straight from the trainer&apos;s GPU to the
        engines&apos; GPUs over NCCL, without the frontend.
      </p>

      <section className="nrrd-world" aria-label="One training step">
        <div className="nrrd-world__head">
          <div className="nrrd-count">
            <p className="nrrd-eyebrow">One training step</p>
            <p className="nrrd-count__value">
              Step {step} of {STEPS}
              <span className="nrrd-count__reward">mean reward {reward.toFixed(3)}</span>
            </p>
          </div>
          <div className="nrrd-spark">
            <svg
              className="nrrd-spark__chart"
              viewBox="0 0 175 32"
              role="img"
              aria-label={`Mean reward of each step in the run, steps 1 to ${STEPS}: ${MEAN_REWARD.map((value) => value.toFixed(3)).join(", ")}. Step ${step} is highlighted.`}
            >
              <line className="nrrd-spark__base" x1={0} y1={30.5} x2={175} y2={30.5} />
              {MEAN_REWARD.map((value, index) => {
                const height = Math.max(2, (value / 0.35) * 28);
                const state = index + 1 === step ? " is-current" : index + 1 < step ? " is-past" : "";
                return (
                  <g key={index} className={`nrrd-spark__bar${state}`}>
                    <title>{`Step ${index + 1}: mean reward ${value.toFixed(3)}`}</title>
                    <rect className="nrrd-spark__hit" x={index * 7} y={0} width={7} height={32} />
                    <rect
                      className="nrrd-spark__fill"
                      x={index * 7 + 1}
                      y={30 - height}
                      width={5}
                      height={height}
                      rx={1.5}
                    />
                  </g>
                );
              })}
            </svg>
            <span className="nrrd-spark__label" aria-hidden="true">
              mean reward, steps 1 to {STEPS}
            </span>
          </div>
          <button type="button" className="nrrd-play" onClick={play}>
            <span className="nrrd-play__icon" aria-hidden="true">
              {playIcon}
            </span>
            {playLabel}
          </button>
          <p className="nrrd-count__note">
            A real step takes about 30 s, the first about 46 s. The animation is sped up, and it plays one stage at a
            time, though in the run the rollouts and the training overlap.
          </p>
        </div>

        <ol className="nrrd-stages" aria-label="Stages of one training step">
          {STAGES.map((item, index) => (
            <li key={item.id}>
              <button
                type="button"
                className={`nrrd-stage-btn${phase > index ? " is-done" : ""}`}
                aria-current={phase === index ? "step" : undefined}
                onClick={() => goTo(index)}
              >
                <span className="nrrd-stage-btn__num" aria-hidden="true">
                  {phase > index ? "✓" : index + 1}
                </span>
                {item.label}
              </button>
            </li>
          ))}
        </ol>

        <div className="nrrd-canvas">
          <svg className="nrrd-svg" viewBox="0 0 800 438" role="img" aria-label={ARIA_LABEL}>
            <rect
              className={`nrrd-zone${focus === "ray" ? " is-focus" : ""}`}
              x={10}
              y={10}
              width={780}
              height={418}
              rx={14}
            />
            <text className="nrrd-zone-label" x={26} y={33}>
              RAY CLUSTER
            </text>
            <text className="nrrd-zone-note" x={774} y={33} textAnchor="end">
              one node · 3 GPUs in use
            </text>

            {WIRES.map((wire) => {
              const state = wireState(wire.id);
              const tone = ` nrrd-tone--${wire.tone}`;
              return (
                <g key={wire.id}>
                  <path className={`nrrd-wire${wire.dashed ? " nrrd-wire--dashed" : ""}${tone}${state}`} d={wire.d} />
                  <polygon className={`nrrd-head${tone}${state}`} points={wire.head} />
                </g>
              );
            })}

            {NODES.map((node) => {
              const small = node.h < 60;
              const hw = hwWidth(node.chip);
              const engine = node.id === "engine0" ? 0 : node.id === "engine1" ? 1 : -1;
              const gridX = node.x + node.w - 12 - (4 * CELL + 3 * CELL_GAP);
              const gridY = node.y + 52;
              return (
                <g key={node.id} className={`nrrd-node nrrd-tone--${node.tone}${nodeState(node)}`}>
                  <title>{node.tip}</title>
                  <rect className="nrrd-node__halo" x={node.x} y={node.y} width={node.w} height={node.h} rx={10} />
                  <rect className="nrrd-node__box" x={node.x} y={node.y} width={node.w} height={node.h} rx={10} />
                  <text className="nrrd-node__title" x={node.x + 12} y={node.y + (small ? 21 : 24)}>
                    {node.title}
                  </text>
                  <g className={`nrrd-hw nrrd-hw--${node.chip === "CPU" ? "cpu" : "gpu"}`}>
                    <rect x={node.x + node.w - 12 - hw} y={node.y + (small ? 8 : 10)} width={hw} height={16} rx={4} />
                    <text x={node.x + node.w - 12 - hw / 2} y={node.y + (small ? 19.5 : 21.5)} textAnchor="middle">
                      {node.chip}
                    </text>
                  </g>
                  {subLines(node).map((line, index) => (
                    <text
                      key={index}
                      className="nrrd-node__sub"
                      x={node.x + 12}
                      y={node.y + (small ? 39 : 42) + index * 16}
                    >
                      {line}
                    </text>
                  ))}

                  {node.id === "env" && showDots
                    ? Array.from({ length: ANSWERS }, (_, index) => (
                        <circle
                          key={`${run}-${index}`}
                          className={`nrrd-dot nrrd-dot--${hitSet.has(index) ? "hit" : "miss"}${stage?.id === "score" ? " is-new" : ""}`}
                          cx={node.x + 17 + index * 10.5}
                          cy={node.y + 61}
                          r={4}
                          style={stage?.id === "score" ? { animationDelay: `${600 + index * 70}ms` } : undefined}
                        />
                      ))
                    : null}

                  {node.id === "trainer" && stage?.id === "train" ? (
                    <g key={`${run}-${step}`} className="nrrd-progress">
                      <rect
                        className="nrrd-progress__track"
                        x={node.x + 12}
                        y={node.y + 50}
                        width={110}
                        height={7}
                        rx={3.5}
                      />
                      <rect
                        className="nrrd-progress__bar"
                        x={node.x + 12}
                        y={node.y + 50}
                        width={110}
                        height={7}
                        rx={3.5}
                        style={{ animationDuration: `${fixed(LOGPROB_S)}s` }}
                      />
                      <rect
                        className="nrrd-progress__track"
                        x={node.x + 126}
                        y={node.y + 50}
                        width={92}
                        height={7}
                        rx={3.5}
                      />
                      <rect
                        className="nrrd-progress__bar"
                        x={node.x + 126}
                        y={node.y + 50}
                        width={92}
                        height={7}
                        rx={3.5}
                        style={{
                          animationDuration: `${fixed(UPDATE_S)}s`,
                          animationDelay: `${fixed(LOGPROB_S)}s`,
                        }}
                      />
                      <text className="nrrd-progress__label" x={node.x + 12} y={node.y + 72}>
                        log-probs ~16 s
                      </text>
                      <text className="nrrd-progress__label" x={node.x + 126} y={node.y + 72}>
                        train ~14 s
                      </text>
                    </g>
                  ) : null}

                  {engine >= 0 ? (
                    <>
                      {animateSync ? (
                        <g key={`${run}-${step}`}>
                          <text
                            className="nrrd-node__sub nrrd-swap-out"
                            x={node.x + 12}
                            y={node.y + 42}
                            style={swapAt(engine)}
                          >
                            paused for the weight update
                          </text>
                          <text
                            className="nrrd-node__sub nrrd-swap-in"
                            x={node.x + 12}
                            y={node.y + 42}
                            style={swapAt(engine)}
                          >
                            resumed with weights v{step}
                          </text>
                          {versionChip(node, `loading v${step}`, " is-loading nrrd-swap-out", swapAt(engine))}
                          {versionChip(node, `weights v${step}`, " nrrd-swap-in", swapAt(engine))}
                        </g>
                      ) : (
                        versionChip(node, version, syncing ? " is-loading" : "")
                      )}
                      <g className="nrrd-cache">
                        <title>
                          The engine&apos;s KV cache, drawn as 8 blocks: the computed state of prompts it has processed,
                          which it reuses. The first 2 blocks hold the chat template and instructions that every prompt
                          starts with; the rest hold this batch&apos;s prompts.
                        </title>
                        <text className="nrrd-cache__label" x={gridX - 7} y={gridY + 16} textAnchor="end">
                          KV cache
                        </text>
                        {Array.from({ length: CELLS }, (_, cell) => {
                          const x = gridX + (cell % 4) * (CELL + CELL_GAP);
                          const y = gridY + Math.floor(cell / 4) * (CELL + CELL_GAP);
                          const shared = cell < SHARED;
                          return (
                            <g key={cell}>
                              <rect className="nrrd-cell" x={x} y={y} width={CELL} height={CELL} rx={2} />
                              {cacheHeld ? (
                                <rect
                                  key={`${run}-${phase}`}
                                  className={`nrrd-cell-fill${shared ? " is-shared" : ""}${filling ? " is-filling" : ""}${animateSync ? " is-flushing" : ""}`}
                                  x={x}
                                  y={y}
                                  width={CELL}
                                  height={CELL}
                                  rx={2}
                                  style={
                                    filling
                                      ? { animationDelay: `${fixed(fillDelay(engine, cell))}s` }
                                      : animateSync
                                        ? { animationDelay: `${fixed(SYNC_ARRIVES_S[engine])}s` }
                                        : undefined
                                  }
                                />
                              ) : null}
                            </g>
                          );
                        })}
                      </g>
                    </>
                  ) : null}
                </g>
              );
            })}

            {WIRES.map((wire) =>
              wire.label ? (
                <text
                  key={wire.id}
                  className={`nrrd-wire-label nrrd-tone--${wire.tone}${wireState(wire.id)}`}
                  x={wire.label.x}
                  y={wire.label.y}
                  textAnchor={wire.label.anchor}
                >
                  {wire.id === "batch" ? batchLabel : wire.label.text}
                </text>
              ) : null,
            )}

            {packets.map((packet) => (
              <g
                key={packet.key}
                className={`nrrd-packet nrrd-packet--${packet.kind}${packet.once ? " is-once" : ""}`}
                style={{
                  animationDelay: `${fixed(packet.begin)}s`,
                  animationDuration: packet.once ? `${fixed(packet.trip + 0.5)}s` : undefined,
                }}
              >
                {packet.kind === "weights" ? (
                  <>
                    <rect x={-15} y={-8.5} width={30} height={17} rx={8.5} />
                    <text x={0} y={3.8} textAnchor="middle">
                      v{step}
                    </text>
                  </>
                ) : (
                  <circle r={packet.kind === "reward" ? 3.6 : 4.2} />
                )}
                <animateMotion
                  ref={startAnimation}
                  data-delay={fixed(packet.begin)}
                  begin="indefinite"
                  dur={`${fixed(packet.trip)}s`}
                  repeatCount={packet.once ? undefined : "indefinite"}
                  fill={packet.once ? "freeze" : undefined}
                  path={
                    packet.kind === "weights" ? WIRE_BY_ID[packet.wire].motionShort : WIRE_BY_ID[packet.wire].motion
                  }
                  keyPoints={packet.reverse ? "1;0" : "0;1"}
                  keyTimes="0;1"
                  calcMode="linear"
                />
              </g>
            ))}
          </svg>
        </div>

        <div className="nrrd-status" aria-live="polite">
          <p className="nrrd-status__title">
            {title}
            {(stage?.owners ?? []).map((owner) => (
              <span key={owner} className={`nrrd-tag nrrd-tag--${owner}`}>
                {OWNER_NAMES[owner]}
              </span>
            ))}
          </p>
          <p className="nrrd-status__text">{text}</p>
        </div>
        <p className="nrrd-footnote">
          Simplified from the tutorial&apos;s validated run: {STEPS} steps on three GPUs, not drawn to time. The mean
          rewards are the run&apos;s; the answer split, the cache contents, and the score dots are illustrative.
        </p>
      </section>
    </div>
  );
}

export default NemoRLRound;
