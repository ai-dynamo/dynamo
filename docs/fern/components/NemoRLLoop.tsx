/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * NemoRLLoop — the parts of the NeMo RL integration, then the reinforcement
 * learning (RL) loop in five steps, from two boxes to NeMo RL with
 * policy.generation.dynamo: true.
 *
 * The tray lists the parts. Each tile's (i) button shows a plain-language
 * summary on hover, keyboard focus, or tap, and a tile lights up on the step
 * that adds its part to the diagram. No tile names a platform: the run inside
 * Ray is the same on Kubernetes, Slurm, and a single machine, and
 * NemoRLPlatformMap shows what starts the Ray cluster on each.
 *
 * The steps are the loop, one round, the software, NeMo RL on Ray, and NeMo
 * RL with Dynamo. The first two can swap their labels for a classroom
 * analogy. The last one flips between NeMo RL alone and NeMo RL with Dynamo
 * and lists what changes. A box that stays from one step to the next slides
 * to its new place. Nothing autoplays.
 *
 * Its numbers follow the NeMo RL tutorial pages: 32 problems x 16 answers a
 * step, 25 steps, a math environment with 8 workers, the Megatron Core
 * trainer on GPU 0, two vLLM engines on GPUs 1 and 2, an NCCL weight sync of
 * about 0.1 s after each step, and lag=1. Keep them in step with the tutorial
 * pages and with NemoRLRound and NemoRLPlatformMap, which draw the same run.
 *
 * WHY "use client": it keeps the step, toggle, and tooltip state. Only
 * effects and event handlers touch document, so the server renders the first
 * step.
 *
 * The CSS lives in NemoRLLoopStyles.tsx, where check_style_components.py
 * guards it. The page-usage example is in README.md.
 */
"use client";

import { type ReactNode, useEffect, useState } from "react";

import { NemoRLLoopStyles } from "./NemoRLLoopStyles";

type Tone = "green" | "amber" | "violet" | "neutral";
type PartId = "model" | "dataset" | "vllm" | "megatron" | "nemorl" | "ray" | "dynamo";
type Point = readonly [number, number];
type Anchor = "start" | "middle" | "end";
type Chip = "CPU" | "GPU" | "GPU 0" | "GPU 1" | "GPU 2";

const STEPS = [
  { label: "The loop" },
  { label: "One round" },
  { label: "The software" },
  { label: "NeMo RL on Ray" },
  { label: "Add Dynamo" },
] as const;

const LAST = STEPS.length - 1;

/** Steps whose labels can switch to the classroom analogy. */
const ANALOGY_STEPS = 2;

const PARTS: ReadonlyArray<{
  id: PartId;
  name: string;
  /** Where a long name may wrap on a narrow screen. */
  wrapAt?: number;
  kind: string;
  tone: Tone;
  /** The step that adds this part to the diagram. */
  step: number;
  about: string;
}> = [
  {
    id: "model",
    name: "Qwen2.5-1.5B",
    kind: "The model",
    tone: "neutral",
    step: 0,
    about:
      "A small open language model. Its 1.5 billion weights are the numbers that decide what it writes, and training changes them so that more of its answers are right.",
  },
  {
    id: "dataset",
    name: "OpenMathInstruct-2",
    wrapAt: 8,
    kind: "Math problems",
    tone: "neutral",
    step: 1,
    about:
      "NVIDIA's dataset of math problems, each with a reference answer, so a few lines of code can mark the model's answer right or wrong. The tutorial trains on 950,000 of its problems.",
  },
  {
    id: "vllm",
    name: "vLLM",
    kind: "Inference engine",
    tone: "green",
    step: 2,
    about:
      "Runs the model on a GPU and generates text. It answers many requests at once and caches the work it did on each prompt, so a prompt that it has already seen starts faster.",
  },
  {
    id: "megatron",
    name: "Megatron Core",
    kind: "Training engine",
    tone: "amber",
    step: 2,
    about:
      "NVIDIA's library for training models on GPUs. Given the answers and their scores, it works out how to change each weight, called the gradient, and applies the change.",
  },
  {
    id: "nemorl",
    name: "NeMo RL",
    kind: "RL framework",
    tone: "amber",
    step: 2,
    about:
      "NVIDIA's library for training models with RL. It runs the loop: it hands problems to vLLM, has the answers scored, has Megatron Core learn from the scores, and copies the new weights back to vLLM, step after step.",
  },
  {
    id: "ray",
    name: "Ray",
    kind: "Distributed Python",
    tone: "violet",
    step: 3,
    about:
      "Runs Python across GPUs and machines. NeMo RL starts each long-running part, such as the trainer and each vLLM engine, as a Ray actor: a process that other code can call like an object.",
  },
  {
    id: "dynamo",
    name: "Dynamo",
    kind: "Inference serving",
    tone: "green",
    step: 4,
    about:
      "Serves models to clients. Here NeMo RL starts a Dynamo frontend inside its own Ray job, and the frontend's KV router sends each rollout request to an engine, weighing how much of the prompt each engine has cached against how busy it is.",
  },
];

/** 24 x 24 line icons, drawn with the tile's ink color. */
const ICONS: Record<PartId, ReactNode> = {
  model: (
    <>
      <circle cx="5" cy="6" r="2" />
      <circle cx="5" cy="18" r="2" />
      <circle cx="12" cy="12" r="2" />
      <circle cx="19" cy="6" r="2" />
      <circle cx="19" cy="18" r="2" />
      <path d="M6.7 7.2 10.3 10.8M6.7 16.8l3.6-3.6M13.7 10.8l3.6-3.6M13.7 13.2l3.6 3.6" />
    </>
  ),
  dataset: (
    <>
      <path d="M6 3h9l4 4v14H6z" />
      <path d="M15 3v4h4M9.5 11.5h5M12 9v5M9.5 17.5h5" />
    </>
  ),
  vllm: (
    <>
      <path d="M4 5h16v11h-9l-5 4v-4H4z" />
      <path d="M8 9h8M8 12h5" />
    </>
  ),
  megatron: <path d="M7 7v10M4 9.5v5M17 7v10M20 9.5v5M7 12h10" />,
  nemorl: (
    <>
      <path d="M19.5 12a7.5 7.5 0 0 1-13 5.1M4.5 12a7.5 7.5 0 0 1 13-5.1" />
      <path d="M17.5 3.5v3.6h-3.6M6.5 20.5v-3.6h3.6" />
    </>
  ),
  ray: (
    <>
      <circle cx="12" cy="12" r="2.6" />
      <circle cx="4.5" cy="5" r="1.7" />
      <circle cx="19.5" cy="5" r="1.7" />
      <circle cx="4.5" cy="19" r="1.7" />
      <circle cx="19.5" cy="19" r="1.7" />
      <path d="M5.8 6.2 10 10.2M18.2 6.2 14 10.2M5.8 17.8 10 13.8M18.2 17.8 14 13.8" />
    </>
  ),
  dynamo: (
    <>
      <path d="M3 12h5M8 12c3 0 3-6 7-6h4M8 12h11M8 12c3 0 3 6 7 6h4" />
      <path d="M17 4l2 2-2 2M17 10l2 2-2 2M17 16l2 2-2 2" />
    </>
  ),
};

type NodeSpec = {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  tone: Tone;
  title: string;
  sub: readonly string[];
  /** Step number badge, for the round's stations. */
  num?: number;
  /** What the part computes on. */
  chip?: Chip;
  /** Holds its own copy of the model weights. */
  weights?: boolean;
};

type Label = {
  text: string;
  x: number;
  y: number;
  anchor?: Anchor;
  /** The zone tint under the label, so its halo matches. Default: the panel. */
  on?: "violet" | "green";
};

type WireSpec = {
  id: string;
  tone: Tone;
  d: string;
  heads: readonly string[];
  dashed?: boolean;
  label?: Label;
  num?: { n: number; x: number; y: number };
};

type ZoneSpec = {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  tone: Tone;
  label: string;
  owner?: string;
  /** A dashed group inside another zone. */
  inner?: boolean;
};

type Scene = {
  aria: string;
  zones: readonly ZoneSpec[];
  nodes: readonly NodeSpec[];
  wires: readonly WireSpec[];
  center?: Label;
};

const r1 = (n: number) => Math.round(n * 10) / 10;
const pt = ([x, y]: Point) => `${r1(x)} ${r1(y)}`;

/** An arrowhead whose tip is `tip`, pointing away from `from`. */
function arrowHead(tip: Point, from: Point): string {
  const [x2, y2] = tip;
  const length = Math.hypot(x2 - from[0], y2 - from[1]) || 1;
  const ux = (x2 - from[0]) / length;
  const uy = (y2 - from[1]) / length;
  const size = 9;
  const bx = x2 - ux * size;
  const by = y2 - uy * size;
  return [
    [x2, y2],
    [bx - uy * size * 0.5, by + ux * size * 0.5],
    [bx + uy * size * 0.5, by - ux * size * 0.5],
  ]
    .map(([x, y]) => `${r1(x)},${r1(y)}`)
    .join(" ");
}

/** `tip`, moved 5 units back toward `from`, so the line ends inside its arrowhead. */
function shorten(tip: Point, from: Point): Point {
  const length = Math.hypot(tip[0] - from[0], tip[1] - from[1]) || 1;
  return [tip[0] - ((tip[0] - from[0]) / length) * 5, tip[1] - ((tip[1] - from[1]) / length) * 5];
}

/** A polyline with an arrowhead at its end, and one at its start too when `both`. */
function line(points: readonly Point[], both = false) {
  const n = points.length;
  const start = both ? shorten(points[0], points[1]) : points[0];
  const end = shorten(points[n - 1], points[n - 2]);
  const d = [start, ...points.slice(1, -1), end].map((p, i) => `${i ? "L" : "M"}${pt(p)}`).join(" ");
  const heads = [arrowHead(points[n - 1], points[n - 2])];
  if (both) heads.push(arrowHead(points[0], points[1]));
  return { d, heads };
}

/** A cubic curve from p0 to p1 with an arrowhead at p1. */
function curve(p0: Point, c1: Point, c2: Point, p1: Point) {
  const end = shorten(p1, c2);
  const c2End: Point = [c2[0] + end[0] - p1[0], c2[1] + end[1] - p1[1]];
  return { d: `M${pt(p0)} C${pt(c1)} ${pt(c2End)} ${pt(end)}`, heads: [arrowHead(p1, c2)] };
}

// The software layout, shared by the last three steps. The left column holds
// the math environment, the loop, and the trainer; the vLLM engines are on
// the right, and Dynamo's processes join in the middle on the last step.
const ENV_BOX = { x: 26, y: 46, w: 200, h: 72 };
const LOOP_BOX = { x: 26, y: 158, w: 200, h: 84 };
const TRAINER_BOX = { x: 26, y: 312, w: 200, h: 84 };
const ENGINE_BOXES = [
  { x: 562, y: 84, w: 204, h: 84 },
  { x: 562, y: 236, w: 204, h: 84 },
] as const;
const ENGINE_ZONE: ZoneSpec = { id: "engines", x: 548, y: 50, w: 234, h: 322, tone: "green", label: "VLLM ENGINES", inner: true };
const RAY_ZONE: ZoneSpec = {
  id: "ray",
  x: 10,
  y: 14,
  w: 780,
  h: 396,
  tone: "violet",
  label: "RAY CLUSTER",
  owner: "started by KubeRay, a Slurm job, or the driver",
};

function engines(sub: string): NodeSpec[] {
  return ENGINE_BOXES.map((box, index): NodeSpec => ({
    id: `engine${index}`,
    ...box,
    tone: "green",
    title: `vLLM engine ${index}`,
    sub: [sub],
    chip: index ? "GPU 2" : "GPU 1",
    weights: true,
  }));
}

/** The math environment and the trainer, around the loop. */
function sideWires(on?: "violet"): WireSpec[] {
  return [
    {
      id: "score",
      tone: "amber",
      ...line(
        [
          [126, 118],
          [126, 158],
        ],
        true,
      ),
      label: { text: "answers out, scores back", x: 136, y: 142, anchor: "start", on },
    },
    {
      id: "batch",
      tone: "amber",
      ...line([
        [126, 242],
        [126, 312],
      ]),
      label: { text: "answers + scores", x: 136, y: 281, anchor: "start", on },
    },
  ];
}

function weights(text: string, on?: "violet"): WireSpec {
  return {
    id: "weights",
    tone: "amber",
    ...line([
      [226, 354],
      [548, 354],
    ]),
    label: { text, x: 387, y: 346, on },
  };
}

function rollouts(text: string, on?: "violet"): WireSpec {
  return {
    id: "rollouts",
    tone: "green",
    ...line(
      [
        [226, 200],
        [548, 200],
      ],
      true,
    ),
    label: { text, x: 387, y: 192, on },
  };
}

function loopScene(analogy: boolean): Scene {
  return {
    aria: analogy
      ? "Two boxes in a loop: the kid takes a quiz and passes the answers to the parents, and the parents help the kid practice."
      : "Two boxes in a loop: the model sends its answers to the trainer, and the trainer sends new weights back to the model.",
    zones: [],
    nodes: [
      {
        id: "trainer",
        x: 70,
        y: 158,
        w: 214,
        h: 92,
        tone: "amber",
        title: analogy ? "Parents" : "Trainer",
        sub: [analogy ? "help the kid practice" : "improves the model"],
      },
      {
        id: "engine0",
        x: 516,
        y: 158,
        w: 214,
        h: 92,
        tone: "green",
        title: analogy ? "Kid" : "Model",
        sub: [analogy ? "takes a quiz" : "answers questions"],
      },
    ],
    wires: [
      {
        id: "weights",
        tone: "amber",
        ...curve([177, 158], [177, 62], [623, 62], [623, 158]),
        label: { text: analogy ? "what the kid practiced" : "new weights", x: 400, y: 76 },
      },
      {
        id: "answers",
        tone: "green",
        ...curve([623, 250], [623, 346], [177, 346], [177, 250]),
        label: { text: analogy ? "marked quiz" : "scored answers", x: 400, y: 344 },
      },
    ],
    center: { text: "↻ repeat", x: 400, y: 209 },
  };
}

function roundScene(analogy: boolean): Scene {
  return {
    aria: analogy
      ? "One round: the quiz's 32 questions go to the kid, the kid's 512 answers go to the teacher, the marked answers go to the parents, and what the kid practiced goes back to the kid."
      : "One round: OpenMathInstruct-2 supplies 32 problems to the model, the model's 512 answers go to a grader, the scored answers go to the trainer, and the trainer sends new weights to the model.",
    zones: [],
    nodes: [
      {
        id: "dataset",
        x: 545,
        y: 22,
        w: 184,
        h: 56,
        tone: "neutral",
        num: 1,
        title: analogy ? "Quiz" : "OpenMathInstruct-2",
        sub: [analogy ? "32 questions" : "32 problems a round"],
      },
      {
        id: "engine0",
        x: 530,
        y: 152,
        w: 214,
        h: 92,
        tone: "green",
        num: 2,
        title: analogy ? "Kid" : "Model",
        sub: [analogy ? "answers each question 16 ways" : "answers each problem 16 times"],
      },
      {
        id: "env",
        x: 40,
        y: 50,
        w: 214,
        h: 84,
        tone: "amber",
        num: 3,
        title: analogy ? "Teacher" : "Grader",
        sub: [analogy ? "marks each answer ✓ or ✗" : "1 if right, 0 if wrong"],
      },
      {
        id: "trainer",
        x: 40,
        y: 254,
        w: 214,
        h: 84,
        tone: "amber",
        num: 4,
        title: analogy ? "Parents" : "Trainer",
        sub: [analogy ? "practice what worked" : "learns from the scores"],
      },
    ],
    wires: [
      {
        id: "problems",
        tone: "neutral",
        ...line([
          [637, 78],
          [637, 152],
        ]),
        label: { text: analogy ? "32 questions" : "32 problems", x: 647, y: 120, anchor: "start" },
      },
      {
        id: "answers",
        tone: "green",
        ...line([
          [530, 176],
          [400, 176],
          [400, 92],
          [254, 92],
        ]),
        label: { text: "512 answers", x: 327, y: 84 },
      },
      {
        id: "scores",
        tone: "amber",
        ...line([
          [147, 134],
          [147, 254],
        ]),
        label: { text: analogy ? "marked answers" : "answers + scores", x: 157, y: 198, anchor: "start" },
      },
      {
        id: "weights",
        tone: "amber",
        ...line([
          [254, 296],
          [637, 296],
          [637, 244],
        ]),
        label: { text: analogy ? "what the kid practiced" : "new weights", x: 446, y: 288 },
        num: { n: 5, x: 300, y: 296 },
      },
    ],
  };
}

function softwareScene(): Scene {
  return {
    aria: "NeMo RL sends problems to two vLLM engines and gets the answers back, has its math environment score them, and passes the scored answers to Megatron Core, which sends new weights to the engines.",
    zones: [ENGINE_ZONE],
    nodes: [
      { id: "env", ...ENV_BOX, tone: "amber", title: "Math environment", sub: ["scores each answer"], chip: "CPU" },
      { id: "loop", ...LOOP_BOX, tone: "amber", title: "NeMo RL", sub: ["runs the loop"], chip: "CPU" },
      {
        id: "trainer",
        ...TRAINER_BOX,
        tone: "amber",
        title: "Megatron Core",
        sub: ["computes the update"],
        chip: "GPU 0",
        weights: true,
      },
      ...engines("generates answers"),
    ],
    wires: [
      ...sideWires(),
      rollouts("problems out, answers back"),
      weights("new weights, copied"),
    ],
  };
}

function rayScene(): Scene {
  return {
    aria: "Inside one Ray cluster, the SingleController sends rollout requests to two vLLM engines in turn, has the math environment score the answers, and passes them to Megatron Core, which broadcasts new weights to the engines over NCCL.",
    zones: [RAY_ZONE, ENGINE_ZONE],
    nodes: [
      {
        id: "env",
        ...ENV_BOX,
        tone: "amber",
        title: "Math environment",
        sub: ["scores each answer", "8 Ray actors"],
        chip: "CPU",
      },
      {
        id: "loop",
        ...LOOP_BOX,
        tone: "amber",
        title: "SingleController",
        sub: ["Ray actor · runs the loop", "rollout + train pumps"],
        chip: "CPU",
      },
      {
        id: "trainer",
        ...TRAINER_BOX,
        tone: "amber",
        title: "Megatron Core",
        sub: ["Ray actor · trains"],
        chip: "GPU 0",
        weights: true,
      },
      ...engines("Ray actor · generates"),
    ],
    wires: [
      ...sideWires("violet"),
      rollouts("rollouts · round-robin", "violet"),
      weights("new weights · NCCL, about 0.1 s", "violet"),
    ],
  };
}

function dynamoScene(): Scene {
  const base = rayScene();
  return {
    aria: "Inside the same Ray cluster, the NeMo RL driver also starts etcd, NATS, and the Dynamo frontend. The SingleController sends rollout requests to the frontend, whose KV router picks a vLLM engine. The engines register in etcd and publish KV-cache events to NATS, which the frontend reads. Scoring, training, and the NCCL weight sync don't change.",
    zones: [
      RAY_ZONE,
      { id: "dynamo", x: 304, y: 46, w: 212, h: 282, tone: "green", label: "DYNAMO", owner: "started by the driver" },
      ENGINE_ZONE,
    ],
    nodes: [
      ...base.nodes,
      { id: "etcd", x: 318, y: 80, w: 110, h: 44, tone: "green", title: "etcd", sub: [], chip: "CPU" },
      {
        id: "frontend",
        x: 318,
        y: 158,
        w: 184,
        h: 84,
        tone: "green",
        title: "Dynamo frontend",
        sub: ["KV router picks an engine"],
        chip: "CPU",
      },
      { id: "nats", x: 318, y: 270, w: 110, h: 44, tone: "green", title: "NATS", sub: [], chip: "CPU" },
    ],
    wires: [
      ...sideWires("violet"),
      {
        id: "rollouts",
        tone: "green",
        ...line(
          [
            [226, 200],
            [318, 200],
          ],
          true,
        ),
        label: { text: "rollouts", x: 265, y: 192, on: "violet" },
      },
      {
        id: "route0",
        tone: "green",
        ...line(
          [
            [502, 186],
            [562, 126],
          ],
          true,
        ),
      },
      {
        id: "route1",
        tone: "green",
        ...line(
          [
            [502, 214],
            [530, 214],
            [530, 278],
            [562, 278],
          ],
          true,
        ),
      },
      {
        id: "register",
        tone: "green",
        dashed: true,
        ...line([
          [548, 102],
          [428, 102],
        ]),
        label: { text: "register", x: 476, y: 94, on: "green" },
      },
      {
        id: "discover",
        tone: "green",
        dashed: true,
        ...line([
          [373, 124],
          [373, 158],
        ]),
      },
      {
        id: "kv",
        tone: "green",
        dashed: true,
        ...line([
          [548, 292],
          [428, 292],
        ]),
        label: { text: "KV events", x: 476, y: 284, on: "green" },
      },
      {
        id: "subscribe",
        tone: "green",
        dashed: true,
        ...line([
          [373, 270],
          [373, 242],
        ]),
      },
      weights("new weights · NCCL, about 0.1 s", "violet"),
    ],
  };
}

function buildScene(index: number, analogy: boolean): Scene {
  switch (index) {
    case 0:
      return loopScene(analogy);
    case 1:
      return roundScene(analogy);
    case 2:
      return softwareScene();
    case 3:
      return rayScene();
    default:
      return dynamoScene();
  }
}

const COMPARE: ReadonlyArray<readonly [string, string, string]> = [
  [
    "vLLM engines",
    "Ray actors that NeMo RL starts, one GPU each",
    "The same actors; each also registers with the frontend and publishes its KV-cache events",
  ],
  [
    "Rollout routing",
    "Each request to the next engine in turn (round-robin)",
    "Through the Dynamo frontend's KV router: cached prompt blocks weighed against load",
  ],
  ["Extra processes", "None", "etcd, NATS, and the Dynamo frontend, which the driver starts and stops"],
  ["Weight sync", "NCCL broadcast from the trainer, about 0.1 s", "Unchanged"],
  ["Loop, scoring, training", "SingleController, math environment, Megatron Core", "Unchanged"],
  ["Separate deployments", "None", "None: no DynamoGraphDeployment or Dynamo operator; Dynamo runs inside the training job"],
];

function stepText(step: number, analogy: boolean, dynamo: boolean): ReactNode {
  switch (step) {
    case 0:
      return analogy ? (
        <p>
          Think of a kid getting better at math. The kid takes a quiz, the teacher marks it, the parents help the kid
          practice what the marks showed, and then the kid takes the next quiz. The kid is the model, and the parents
          are the trainer.
        </p>
      ) : (
        <p>
          Reinforcement learning (RL) trains a model by practice. The model answers questions, each answer gets a
          score, and the trainer adjusts the model&apos;s weights so that the answers that scored well become more
          likely. Then the adjusted model answers the next questions. Generating the answers is called a{" "}
          <b>rollout</b>.
        </p>
      );
    case 1:
      return analogy ? (
        <>
          <p>
            ① The quiz has 32 questions. ② The kid answers each one 16 different ways. ③ The teacher marks every
            answer right or wrong, and the marked quiz goes home. ④ The parents compare the right and wrong answers to
            each question and practice what the right ones did. ⑤ The kid takes the next quiz.
          </p>
          <p className="nrll-caveat">
            <b>Where the analogy breaks:</b> the teacher only marks; working out what to change is the parents&apos;
            job, and that&apos;s where the trainer does its math. And the model exists more than once: copies of it
            take the quizzes while another copy studies, so after each lesson the studied weights are copied to the
            quiz-takers.
          </p>
        </>
      ) : (
        <p>
          ① OpenMathInstruct-2 supplies 32 problems. ② The model answers each one 16 times, 512 answers in all. ③ A
          grader scores each answer: 1 if its final answer matches the dataset&apos;s answer, 0 if not. That score is
          the <b>reward</b>. ④ The trainer compares the 16 answers to each problem and adjusts the weights so that the
          above-average answers become more likely and the rest less likely. That comparison within a group is GRPO,
          the tutorial&apos;s algorithm. ⑤ The new weights go back to the model. NeMo RL calls each round a{" "}
          <b>step</b>, and the tutorial runs 25.
        </p>
      );
    case 2:
      return (
        <p>
          NeMo RL runs the loop. It sends the problems to two vLLM engines, one GPU each, and has its math environment
          score the answers. Then it passes the scored answers to Megatron Core, which computes the weight update on a
          third GPU. The engines and the trainer each hold their own copy of the weights, so after every update NeMo
          RL copies the new weights into the engines. That copy is the <b>weight sync</b>.
        </p>
      );
    case 3:
      return (
        <p>
          NeMo RL&apos;s driver script starts every part as a Ray actor in one Ray cluster. The SingleController runs
          the loop as two pumps at once: the rollout pump keeps the engines generating while the train pump trains, so
          the engines stay one batch ahead, and each step trains on answers from the weights one update earlier (
          <code>lag=1</code>). It sends each rollout request to the next engine in turn. After each step, it pauses the
          engines, the trainer broadcasts the new weights to both over NCCL, GPU to GPU, in about 0.1 s, and the
          engines drop the prompts they cached with the old weights before they resume.
        </p>
      );
    default:
      return dynamo ? (
        <p>
          With <code>policy.generation.dynamo: true</code>, the NeMo RL driver also starts three Dynamo processes as
          its own child processes, not Ray actors: etcd, where each vLLM engine registers; NATS, which carries the
          engines&apos; KV-cache events, reports of the prompt blocks each one has cached; and the Dynamo frontend.
          Each rollout request now goes to the frontend, whose KV router picks an engine by how much of the prompt it
          already has cached, weighed against how busy it is. Evaluation and multimodal requests still go to the
          engines directly. When training ends, the driver stops all three processes.
        </p>
      ) : (
        <p>
          Without Dynamo, NeMo RL sends each rollout request straight to the next vLLM engine in turn. Switch to{" "}
          <b>With Dynamo</b> to see what it adds.
        </p>
      );
  }
}

/**
 * Text rows inside a node. A node with a chip or a weights tag keeps its text
 * at the top, clear of the bottom row, unless it has only a title; any other
 * node centers its text.
 */
function nodeText(node: NodeSpec) {
  const lines = node.sub.length;
  const top = (node.chip || node.weights) && lines ? 10 : Math.round((node.h - 18 - 16 * lines) / 2);
  return {
    titleY: top + 14,
    subY: (index: number) => top + 31 + 16 * index,
    weightsY: top + 18 + 16 * lines + 4,
  };
}

/** Width of a chip's rect: room for its monospace text. */
const chipWidth = (chip: Chip) => Math.round(chip.length * 6.6 + 14);

function Diagram({ scene }: { scene: Scene }) {
  return (
    <svg className="nrll-svg" viewBox="0 0 800 420" role="img" aria-label={scene.aria}>
      {scene.zones.map((zone) => (
        <g key={zone.id} className={`nrll-zone nrll-tone--${zone.tone}${zone.inner ? " nrll-zone--inner" : ""}`}>
          <rect x={zone.x} y={zone.y} width={zone.w} height={zone.h} rx={zone.inner ? 12 : 14} />
          <text className="nrll-zone__label" x={zone.x + 16} y={zone.y + 20}>
            {zone.label}
          </text>
          {zone.owner ? (
            <text className="nrll-zone__owner" x={zone.x + zone.w - 14} y={zone.y + 20} textAnchor="end">
              {zone.owner}
            </text>
          ) : null}
        </g>
      ))}

      {scene.wires.map((wire) => (
        <g key={wire.id + wire.d} className={`nrll-wire nrll-tone--${wire.tone}${wire.dashed ? " nrll-wire--dashed" : ""}`}>
          <path d={wire.d} />
          {wire.heads.map((head) => (
            <polygon key={head} points={head} />
          ))}
        </g>
      ))}

      {scene.nodes.map((node) => {
        const text = nodeText(node);
        const chipW = node.chip ? chipWidth(node.chip) : 0;
        return (
          <g
            key={node.id}
            className={`nrll-node nrll-tone--${node.tone}`}
            style={{ transform: `translate(${node.x}px, ${node.y}px)` }}
          >
            <rect className="nrll-node__box" width={node.w} height={node.h} rx={10} />
            <text className="nrll-node__title" x={14} y={text.titleY}>
              {node.title}
            </text>
            {node.sub.map((line, index) => (
              <text key={line} className="nrll-node__sub" x={14} y={text.subY(index)}>
                {line}
              </text>
            ))}
            {node.weights ? (
              <g className="nrll-weights">
                <rect x={14} y={text.weightsY} width={58} height={16} rx={8} />
                <text x={43} y={text.weightsY + 11.5} textAnchor="middle">
                  weights
                </text>
              </g>
            ) : null}
            {node.chip ? (
              <g className={`nrll-chip nrll-chip--${node.chip.startsWith("GPU") ? "gpu" : "cpu"}`}>
                <rect x={node.w - 12 - chipW} y={node.h - 27} width={chipW} height={17} rx={4} />
                <text x={node.w - 12 - chipW / 2} y={node.h - 15} textAnchor="middle">
                  {node.chip}
                </text>
              </g>
            ) : null}
            {node.num ? (
              <g className="nrll-num">
                <circle cx={2} cy={2} r={11} />
                <text x={2} y={6.5} textAnchor="middle">
                  {node.num}
                </text>
              </g>
            ) : null}
          </g>
        );
      })}

      {scene.wires.map((wire) => (
        <g key={`label-${wire.id}-${wire.d}`} className={`nrll-tone--${wire.tone}`}>
          {wire.label ? (
            <text
              className={`nrll-wire__label${wire.label.on ? ` nrll-wire__label--on-${wire.label.on}` : ""}`}
              x={wire.label.x}
              y={wire.label.y}
              textAnchor={wire.label.anchor ?? "middle"}
            >
              {wire.label.text}
            </text>
          ) : null}
          {wire.num ? (
            <g className="nrll-num">
              <circle cx={wire.num.x} cy={wire.num.y} r={11} />
              <text x={wire.num.x} y={wire.num.y + 4.5} textAnchor="middle">
                {wire.num.n}
              </text>
            </g>
          ) : null}
        </g>
      ))}

      {scene.center ? (
        <text className="nrll-center" x={scene.center.x} y={scene.center.y} textAnchor="middle">
          {scene.center.text}
        </text>
      ) : null}
    </svg>
  );
}

export function NemoRLLoop() {
  const [step, setStep] = useState(0);
  const [analogy, setAnalogy] = useState(false);
  const [dynamo, setDynamo] = useState(true);
  // The part whose summary was opened by a click or tap. Hover and keyboard
  // focus show a summary through CSS alone.
  const [tip, setTip] = useState<PartId | null>(null);

  useEffect(() => {
    if (!tip) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setTip(null);
    };
    const onPointer = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof Element && target.closest(`[data-part="${tip}"]`)) return;
      setTip(null);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointer);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointer);
    };
  }, [tip]);

  const showAnalogy = analogy && step < ANALOGY_STEPS;
  const scene = buildScene(step === LAST && !dynamo ? LAST - 1 : step, showAnalogy);
  const next = () => setStep(step === LAST ? 0 : step + 1);

  return (
    <div className="nrll not-prose">
      <NemoRLLoopStyles />

      <p className="nrll-eyebrow">The parts</p>
      <ul className="nrll-tray">
        {PARTS.map((part) => {
          const state = part.step === step ? "is-new" : part.step < step ? "is-seen" : "is-later";
          return (
            <li
              key={part.id}
              data-part={part.id}
              className={`nrll-part nrll-tone--${part.tone} ${state}${tip === part.id ? " is-open" : ""}`}
            >
              <span className="nrll-part__icon" aria-hidden="true">
                <svg viewBox="0 0 24 24">{ICONS[part.id]}</svg>
              </span>
              <span className="nrll-part__text">
                <span className="nrll-part__name">
                  {part.wrapAt ? (
                    <>
                      {part.name.slice(0, part.wrapAt)}
                      <wbr />
                      {part.name.slice(part.wrapAt)}
                    </>
                  ) : (
                    part.name
                  )}
                </span>
                <span className="nrll-part__kind">{part.kind}</span>
              </span>
              <button
                type="button"
                className="nrll-part__info"
                aria-label={`What is ${part.name}?`}
                aria-describedby={`nrll-tip-${part.id}`}
                aria-expanded={tip === part.id}
                onClick={() => setTip(tip === part.id ? null : part.id)}
              >
                i
              </button>
              <span role="tooltip" id={`nrll-tip-${part.id}`} className="nrll-tip">
                {part.about}
              </span>
            </li>
          );
        })}
      </ul>
      <p className="nrll-caption">
        Hover or tap <span className="nrll-caption__i">i</span> for a plain-language summary. Each part lights up on
        the step that adds it.
      </p>

      <section className="nrll-world" aria-label="The RL loop, step by step">
        <div className="nrll-head">
          <div className="nrll-head__title">
            <p className="nrll-eyebrow">
              Step {step + 1} of {STEPS.length}
            </p>
            <p className="nrll-title">{STEPS[step].label}</p>
          </div>
          <div className="nrll-controls">
            {step < ANALOGY_STEPS ? (
              <button
                type="button"
                className="nrll-toggle"
                aria-pressed={analogy}
                onClick={() => setAnalogy(!analogy)}
              >
                <span className="nrll-toggle__box" aria-hidden="true">
                  {analogy ? "✓" : ""}
                </span>
                Classroom analogy
              </button>
            ) : null}
            {step === LAST ? (
              <div className="nrll-seg" role="group" aria-label="Compare">
                <button type="button" aria-pressed={!dynamo} onClick={() => setDynamo(false)}>
                  NeMo RL alone
                </button>
                <button type="button" aria-pressed={dynamo} onClick={() => setDynamo(true)}>
                  With Dynamo
                </button>
              </div>
            ) : null}
            <button type="button" className="nrll-nav" onClick={() => setStep(step - 1)} disabled={step === 0}>
              <span aria-hidden="true">←</span> Back
            </button>
            <button type="button" className="nrll-nav nrll-nav--next" onClick={next}>
              {step === LAST ? "Start over" : `Next: ${STEPS[step + 1].label}`}{" "}
              <span aria-hidden="true">{step === LAST ? "↺" : "→"}</span>
            </button>
          </div>
        </div>

        <ol className="nrll-steps" aria-label="Steps">
          {STEPS.map((item, index) => (
            <li key={item.label}>
              <button
                type="button"
                className={`nrll-step${index < step ? " is-done" : ""}`}
                aria-current={index === step ? "step" : undefined}
                onClick={() => setStep(index)}
              >
                <span className="nrll-step__num" aria-hidden="true">
                  {index + 1}
                </span>
                {item.label}
              </button>
            </li>
          ))}
        </ol>

        <div className="nrll-stage">
          <Diagram scene={scene} />
        </div>

        <div className="nrll-status" aria-live="polite">
          {stepText(step, showAnalogy, dynamo)}
          {step === LAST ? (
            <table className="nrll-compare">
              <thead>
                <tr>
                  <th scope="col">
                    <span className="nrll-sr">Part</span>
                  </th>
                  <th scope="col" className={dynamo ? "" : "is-current"}>
                    NeMo RL alone
                  </th>
                  <th scope="col" className={dynamo ? "is-current" : ""}>
                    With Dynamo
                  </th>
                </tr>
              </thead>
              <tbody>
                {COMPARE.map(([part, alone, withDynamo]) => (
                  <tr key={part}>
                    <th scope="row">{part}</th>
                    <td className={dynamo ? "" : "is-current"} data-label="NeMo RL alone">
                      {alone}
                    </td>
                    <td className={dynamo ? "is-current" : ""} data-label="With Dynamo">
                      {withDynamo}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
      </section>
    </div>
  );
}

export default NemoRLLoop;
