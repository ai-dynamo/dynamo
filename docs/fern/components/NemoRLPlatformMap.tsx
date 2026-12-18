/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * NemoRLPlatformMap — where each part of the NeMo RL integration runs, and
 * what starts it, on Kubernetes, on Slurm, and on one machine.
 *
 * The Ray cluster in the middle is the same on every platform and uses the
 * arrangement that NemoRLRound uses: NeMo RL's actors on the left, the Dynamo
 * frontend in the middle, and the vLLM engines on the right, with NATS and
 * etcd between them. The NeMo RL driver sits across the top of the cluster,
 * because it starts everything below it. The platform toggle changes only
 * what surrounds the cluster: what you run, what starts the Ray cluster,
 * where the model and dataset live, and where the driver's log goes.
 *
 * Play walks through the selected platform's launch steps and stops after
 * the last one. Each step lights the parts it involves and dims the rest.
 * The step pills select a step directly. Nothing autoplays.
 *
 * Its facts follow the NeMo RL tutorial pages: 3 GPUs (one trainer, two
 * engines), a Slurm node with 8 GPUs of which the run uses 3, the RayJob and
 * volume names, and the log locations. Keep them in step with those pages.
 *
 * WHY "use client": it keeps the platform, step, and playback state. Only
 * effects and handlers run in the browser, so the server renders the
 * Kubernetes view with no step selected.
 *
 * The CSS lives in NemoRLPlatformMapStyles.tsx, where check_style_components.py
 * guards it. The page-usage example is in README.md.
 */
"use client";

import { type ReactNode, useEffect, useState } from "react";

import { NemoRLPlatformMapStyles } from "./NemoRLPlatformMapStyles";

type PlatformId = "kubernetes" | "slurm" | "single";
type Tone = "amber" | "green" | "violet" | "slate" | "neutral";
type PartId =
  | "you"
  | "l1"
  | "l2"
  | "frame"
  | "driver"
  | "controller"
  | "env"
  | "trainer"
  | "frontend"
  | "nats"
  | "etcd"
  | "engine0"
  | "engine1"
  | "idle"
  | "storage"
  | "log";
type ArrowId = "you-l1" | "l1-l2" | "l1-frame" | "l2-driver" | "mount" | "log";
type Point = readonly [number, number];
type Box = { x: number; y: number; w: number; h: number };

type Launcher = { title: string; sub: string; tone: Tone };

type Step = {
  title: string;
  text: ReactNode;
  parts: readonly PartId[];
  arrows: readonly ArrowId[];
  /** The Ray cluster ended with the job. */
  gone?: boolean;
};

type Platform = {
  id: PlatformId;
  label: string;
  summary: ReactNode;
  you: { title: string; sub: string };
  l1: Launcher;
  l2?: Launcher;
  arrows: Partial<Record<ArrowId, string>>;
  frameLabel: string;
  frameNote: string;
  storage: { title: string; sub: string; lines: readonly string[] };
  log: { sub: string; lines: readonly string[] };
  steps: readonly Step[];
  aria: string;
};

const STEP_MS = 3200;

const VIEW_W = 840;
const VIEW_H = 490;

const FRAME: Box = { x: 24, y: 108, w: 600, h: 368 };

const BOX: Record<Exclude<PartId, "frame" | "idle">, Box> = {
  you: { x: 24, y: 20, w: 150, h: 56 },
  l1: { x: 232, y: 20, w: 168, h: 56 },
  l2: { x: 458, y: 20, w: 166, h: 56 },
  driver: { x: 40, y: 140, w: 568, h: 46 },
  controller: { x: 40, y: 202, w: 184, h: 70 },
  env: { x: 40, y: 290, w: 184, h: 70 },
  trainer: { x: 40, y: 390, w: 184, h: 70 },
  frontend: { x: 242, y: 202, w: 150, h: 70 },
  engine0: { x: 410, y: 202, w: 198, h: 70 },
  nats: { x: 410, y: 290, w: 90, h: 58 },
  etcd: { x: 518, y: 290, w: 90, h: 58 },
  engine1: { x: 410, y: 366, w: 198, h: 70 },
  storage: { x: 652, y: 108, w: 172, h: 176 },
  log: { x: 652, y: 300, w: 172, h: 112 },
};

/** Slurm's idle GPUs: the rest of the node's 8. */
const IDLE_X = 242;
const IDLE_Y = 448;
const IDLE_GPUS = [3, 4, 5, 6, 7] as const;

const ARROW_PATHS: Record<ArrowId, readonly Point[]> = {
  "you-l1": [
    [174, 48],
    [232, 48],
  ],
  "l1-l2": [
    [400, 48],
    [458, 48],
  ],
  "l1-frame": [
    [316, 76],
    [316, 108],
  ],
  "l2-driver": [
    [474, 76],
    [474, 140],
  ],
  mount: [
    [624, 196],
    [652, 196],
  ],
  log: [
    [624, 356],
    [652, 356],
  ],
};

const ARROW_LABEL_AT: Partial<Record<ArrowId, { x: number; y: number; anchor: "start" | "middle" }>> = {
  "you-l1": { x: 203, y: 40, anchor: "middle" },
  "l1-l2": { x: 429, y: 40, anchor: "middle" },
  "l1-frame": { x: 324, y: 97, anchor: "start" },
  "l2-driver": { x: 482, y: 97, anchor: "start" },
};

/** The parts inside the Ray cluster, which end with the job. */
const CLUSTER_PARTS: readonly PartId[] = [
  "frame",
  "driver",
  "controller",
  "env",
  "trainer",
  "frontend",
  "nats",
  "etcd",
  "engine0",
  "engine1",
  "idle",
];

const STARTED_BY_DRIVER: readonly PartId[] = [
  "driver",
  "controller",
  "env",
  "trainer",
  "frontend",
  "nats",
  "etcd",
  "engine0",
  "engine1",
];

const C = ({ children }: { children: ReactNode }) => <code>{children}</code>;

const DRIVER_STARTS: ReactNode = (
  <>
    The driver joins the Ray cluster and starts etcd, NATS, and the Dynamo frontend as its own processes. Then it starts
    the SingleController, the math environment, the trainer, and the two engines as Ray actors, and the engines register
    with the frontend.
  </>
);

const PLATFORMS: readonly Platform[] = [
  {
    id: "kubernetes",
    label: "Kubernetes",
    summary: (
      <>
        A KubeRay <C>RayJob</C> runs the training job. KubeRay creates a Ray cluster of one head Pod with 3 GPUs, and a
        submitter Pod submits the training command to it. Validated on AKS with H100 GPUs.
      </>
    ),
    you: { title: "You", sub: "kubectl apply" },
    l1: { title: "KubeRay operator", sub: "watches RayJobs", tone: "violet" },
    l2: { title: "Submitter Pod", sub: "ray job submit", tone: "violet" },
    arrows: { "you-l1": "RayJob", "l1-l2": "starts", "l1-frame": "creates", "l2-driver": "port 8265", mount: "", log: "" },
    frameLabel: "RAY HEAD POD · THE RAY CLUSTER",
    frameNote: "3 GPUs",
    storage: {
      title: "Volume",
      sub: "nemo-rl-data at /data",
      lines: ["model and dataset", "converted model", "vLLM compile cache"],
    },
    log: { sub: "streamed by the submitter", lines: ["kubectl logs -f", "job/nemo-rl-grpo"] },
    steps: [
      {
        title: "You apply the RayJob",
        text: (
          <>
            <C>kubectl apply</C> stores the RayJob <C>nemo-rl-grpo</C> in the cluster. The KubeRay operator, which you
            installed once with Helm, picks it up.
          </>
        ),
        parts: ["you", "l1"],
        arrows: ["you-l1"],
      },
      {
        title: "KubeRay creates the Ray cluster",
        text: (
          <>
            The operator creates a RayCluster with one head Pod in the NeMo RL image: 3 GPUs, 32 CPUs, and 320 GiB, with
            the <C>nemo-rl-data</C> volume mounted at <C>/data</C>. Ray starts in the Pod.
          </>
        ),
        parts: ["l1", "frame", "storage"],
        arrows: ["l1-frame", "mount"],
      },
      {
        title: "The submitter submits the job",
        text: (
          <>
            Once Ray is ready, the operator starts a submitter Pod. It runs <C>ray job submit</C> against the head's
            port 8265, and Ray starts the training command as the driver.
          </>
        ),
        parts: ["l1", "l2", "frame", "driver"],
        arrows: ["l1-l2", "l2-driver"],
      },
      {
        title: "The driver starts Dynamo and the actors",
        text: DRIVER_STARTS,
        parts: ["frame", ...STARTED_BY_DRIVER],
        arrows: [],
      },
      {
        title: "You follow the log",
        text: (
          <>
            The submitter streams the driver's log, so <C>kubectl logs -f job/nemo-rl-grpo</C> follows training from
            your workstation.
          </>
        ),
        parts: ["you", "l2", "driver", "log"],
        arrows: ["log"],
      },
      {
        title: "KubeRay cleans up",
        text: (
          <>
            When the training command exits, the job succeeds. 30 seconds later the operator deletes the Ray cluster
            and everything in it. The volume stays, with the model, the dataset, and the caches.
          </>
        ),
        parts: ["l1", "storage"],
        arrows: [],
        gone: true,
      },
    ],
    aria:
      "Kubernetes: you apply a RayJob. The KubeRay operator creates a Ray head Pod with 3 GPUs, which holds the Ray cluster, and starts a submitter Pod that submits the training command on port 8265. In the Ray cluster, the NeMo RL driver starts etcd, NATS, and the Dynamo frontend, and starts the SingleController, the math environment, the Megatron Core trainer on GPU 0, and two vLLM engines on GPUs 1 and 2 as Ray actors. The nemo-rl-data volume is mounted at /data. kubectl logs follows the driver's log through the submitter.",
  },
  {
    id: "slurm",
    label: "Slurm",
    summary: (
      <>
        NeMo RL's <C>ray.sub</C> launcher runs the training job on one whole node. It starts a container and Ray on the
        node, then runs the training command in it. Not yet run end to end.
      </>
    ),
    you: { title: "You", sub: "sbatch ray.sub" },
    l1: { title: "Slurm", sub: "allocates a whole node", tone: "slate" },
    l2: { title: "ray.sub", sub: "runs on the node", tone: "slate" },
    arrows: { "you-l1": "sbatch", "l1-l2": "starts", "l2-driver": "srun · COMMAND", mount: "", log: "" },
    frameLabel: "CONTAINER ON THE NODE · THE RAY CLUSTER",
    frameNote: "8 GPUs · 3 in use",
    storage: {
      title: "Shared filesystem",
      sub: "WORKDIR",
      lines: ["same path in the container", "image file (.sqsh)", "model, dataset, caches", "<job ID>-logs/"],
    },
    log: { sub: "on the shared filesystem", lines: ["tail -F <job ID>-logs/", "ray-driver.log"] },
    steps: [
      {
        title: "You submit ray.sub",
        text: (
          <>
            From a login node, <C>sbatch ray.sub</C> queues NeMo RL's launcher, with <C>CONTAINER</C>, <C>MOUNTS</C>,
            and <C>COMMAND</C> in its environment.
          </>
        ),
        parts: ["you", "l1"],
        arrows: ["you-l1"],
      },
      {
        title: "Slurm allocates a whole node",
        text: (
          <>
            When a node is free, Slurm gives the job all of it and starts <C>ray.sub</C> there. The node here has 8
            GPUs. The run uses 3, and 5 stay idle.
          </>
        ),
        parts: ["l1", "l2", "idle"],
        arrows: ["l1-l2"],
      },
      {
        title: "ray.sub starts a container and Ray",
        text: (
          <>
            <C>ray.sub</C> starts a container from the <C>.sqsh</C> image file on the shared filesystem with{" "}
            <C>srun</C>, mounts <C>WORKDIR</C> at the same path, and starts Ray in it with all of the node's GPUs.
          </>
        ),
        parts: ["l2", "frame", "idle", "storage"],
        arrows: ["l2-driver", "mount"],
      },
      {
        title: "ray.sub runs the training command",
        text: (
          <>
            When every GPU has joined Ray, <C>ray.sub</C> runs <C>COMMAND</C> in the container as the driver.{" "}
            {DRIVER_STARTS}
          </>
        ),
        parts: ["l2", "frame", ...STARTED_BY_DRIVER],
        arrows: ["l2-driver"],
      },
      {
        title: "You follow the log",
        text: (
          <>
            The driver's output goes to <C>&lt;job ID&gt;-logs/ray-driver.log</C> in <C>WORKDIR</C>, so{" "}
            <C>tail -F</C> follows it from the login node.
          </>
        ),
        parts: ["you", "driver", "storage", "log"],
        arrows: ["log"],
      },
      {
        title: "The job ends",
        text: (
          <>
            When <C>COMMAND</C> exits, <C>ray.sub</C> stops Ray, the job ends, and Slurm frees the node.{" "}
            <C>WORKDIR</C> keeps the image file, the model, the dataset, the caches, and the logs.
          </>
        ),
        parts: ["l1", "storage"],
        arrows: [],
        gone: true,
      },
    ],
    aria:
      "Slurm: from a login node you submit NeMo RL's ray.sub batch script with sbatch. Slurm allocates a whole node with 8 GPUs and starts ray.sub on it. ray.sub starts a container from the .sqsh image file with srun, starts Ray in it, and runs the training command as the driver. In the Ray cluster, the NeMo RL driver starts etcd, NATS, and the Dynamo frontend, and starts the SingleController, the math environment, the Megatron Core trainer on GPU 0, and two vLLM engines on GPUs 1 and 2 as Ray actors; GPUs 3 to 7 stay idle. The shared filesystem holds the image file, the model, the dataset, the caches, and the driver's log.",
  },
  {
    id: "single",
    label: "Single machine",
    summary: (
      <>
        One Docker container runs the training job. The training command finds no Ray cluster, so it starts one in the
        container. Validated by running the same container commands as Pods on AKS with H100 GPUs.
      </>
    ),
    you: { title: "You", sub: "docker run --gpus 3" },
    l1: { title: "Docker", sub: "starts one container", tone: "slate" },
    arrows: { "you-l1": "run", "l1-frame": "starts", mount: "", log: "" },
    frameLabel: "CONTAINER · THE RAY CLUSTER",
    frameNote: "3 GPUs",
    storage: {
      title: "Data directory",
      sub: "DATA_DIR at /data",
      lines: ["model and dataset", "converted model", "vLLM compile cache"],
    },
    log: { sub: "the container's output", lines: ["docker logs -f", "nemo-rl-grpo"] },
    steps: [
      {
        title: "You start the container",
        text: (
          <>
            <C>docker run --gpus 3</C> starts one container from the NeMo RL image, with <C>DATA_DIR</C> mounted at{" "}
            <C>/data</C>. Its command is the training command.
          </>
        ),
        parts: ["you", "l1", "frame", "storage"],
        arrows: ["you-l1", "l1-frame", "mount"],
      },
      {
        title: "The driver starts Ray",
        text: (
          <>
            The training command is the driver. It finds no Ray cluster, so it starts one inside the container, with the
            container's 3 GPUs.
          </>
        ),
        parts: ["frame", "driver"],
        arrows: [],
      },
      {
        title: "The driver starts Dynamo and the actors",
        text: DRIVER_STARTS,
        parts: ["frame", ...STARTED_BY_DRIVER],
        arrows: [],
      },
      {
        title: "You follow the log",
        text: (
          <>
            <C>docker logs -f nemo-rl-grpo</C> follows the driver's output.
          </>
        ),
        parts: ["you", "driver", "log"],
        arrows: ["log"],
      },
      {
        title: "The container stops",
        text: (
          <>
            When the training command exits, Ray stops with it and the container exits. <C>DATA_DIR</C> keeps the
            model, the dataset, and the caches.
          </>
        ),
        parts: ["l1", "storage"],
        arrows: [],
        gone: true,
      },
    ],
    aria:
      "Single machine: you start one container with docker run --gpus 3. The training command in it is the NeMo RL driver, which finds no Ray cluster and starts one in the container with its 3 GPUs. The driver starts etcd, NATS, and the Dynamo frontend, and starts the SingleController, the math environment, the Megatron Core trainer on GPU 0, and two vLLM engines on GPUs 1 and 2 as Ray actors. The data directory is mounted at /data, and docker logs follows the driver's output.",
  },
];

/** The parts inside the cluster, drawn the same on every platform. */
const CLUSTER_NODES: ReadonlyArray<{
  id: PartId & keyof typeof BOX;
  title: string;
  sub: string;
  chip: string;
  tone: Tone;
}> = [
  {
    id: "driver",
    title: "NeMo RL driver",
    sub: "the training command · starts etcd, NATS, the frontend, then the Ray actors",
    chip: "CPU",
    tone: "amber",
  },
  { id: "controller", title: "SingleController", sub: "Ray actor · runs the loop", chip: "CPU", tone: "amber" },
  { id: "env", title: "Math environment", sub: "Ray actors · scoring", chip: "CPU", tone: "amber" },
  { id: "trainer", title: "Megatron Core", sub: "Ray actor · trains", chip: "GPU 0", tone: "amber" },
  { id: "frontend", title: "Dynamo frontend", sub: "process · KV router", chip: "CPU", tone: "green" },
  { id: "engine0", title: "vLLM engine 0", sub: "Ray actor · generates", chip: "GPU 1", tone: "green" },
  { id: "nats", title: "NATS", sub: "", chip: "CPU", tone: "green" },
  { id: "etcd", title: "etcd", sub: "", chip: "CPU", tone: "green" },
  { id: "engine1", title: "vLLM engine 1", sub: "Ray actor · generates", chip: "GPU 2", tone: "green" },
];

function arrowHead(points: readonly Point[]): string {
  const [x2, y2] = points[points.length - 1];
  const [x1, y1] = points[points.length - 2];
  const length = Math.hypot(x2 - x1, y2 - y1) || 1;
  const ux = (x2 - x1) / length;
  const uy = (y2 - y1) / length;
  const bx = x2 - ux * 8;
  const by = y2 - uy * 8;
  return `${x2},${y2} ${bx - uy * 4.5},${by + ux * 4.5} ${bx + uy * 4.5},${by - ux * 4.5}`;
}

function pathData(points: readonly Point[]): string {
  return points.map(([x, y], index) => `${index === 0 ? "M" : "L"}${x} ${y}`).join(" ");
}

export function NemoRLPlatformMap() {
  const [platformId, setPlatformId] = useState<PlatformId>("kubernetes");
  const [step, setStep] = useState(-1);
  const [playing, setPlaying] = useState(false);

  const platform = PLATFORMS.find((entry) => entry.id === platformId) ?? PLATFORMS[0];
  const steps = platform.steps;
  const active = step >= 0 ? steps[step] : null;
  const last = steps.length - 1;

  useEffect(() => {
    if (!playing) return undefined;
    if (step >= last) {
      setPlaying(false);
      return undefined;
    }
    const timer = window.setTimeout(() => setStep((current) => Math.min(current + 1, last)), step < 0 ? 0 : STEP_MS);
    return () => window.clearTimeout(timer);
  }, [playing, step, last]);

  const choosePlatform = (id: PlatformId) => {
    setPlatformId(id);
    setStep(-1);
    setPlaying(false);
  };

  const togglePlay = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (step >= last) setStep(-1);
    setPlaying(true);
  };

  const chooseStep = (index: number) => {
    setPlaying(false);
    setStep((current) => (current === index ? -1 : index));
  };

  const gone = active?.gone ?? false;
  const partClass = (id: PartId): string => {
    if (gone && CLUSTER_PARTS.includes(id)) return " is-gone";
    if (!active) return "";
    return active.parts.includes(id) ? " is-on" : " is-dim";
  };
  const arrowClass = (id: ArrowId): string => {
    if (!active) return "";
    return active.arrows.includes(id) ? " is-on" : " is-dim";
  };

  const playLabel = playing ? "Pause" : step >= last ? "Replay" : step >= 0 ? "Resume" : "Play";
  const playIcon = playing ? "❚❚" : step >= last ? "↺" : "▶";

  const launcher = (id: "l1" | "l2", spec: Launcher) => {
    const box = BOX[id];
    return (
      <g key={id} className={`nrpm-part nrpm-launcher nrpm-tone--${spec.tone}${partClass(id)}`}>
        <rect className="nrpm-box" x={box.x} y={box.y} width={box.w} height={box.h} rx={10} />
        <text className="nrpm-title" x={box.x + 12} y={box.y + 23}>
          {spec.title}
        </text>
        <text className="nrpm-sub nrpm-mono" x={box.x + 12} y={box.y + 42}>
          {spec.sub}
        </text>
      </g>
    );
  };

  return (
    <div className={`nrpm${active ? " nrpm--focus" : ""}`}>
      <NemoRLPlatformMapStyles />
      <section className="nrpm-world" aria-label="Where each part runs">
        <div className="nrpm-world__head">
          <div className="nrpm-intro">
            <p className="nrpm-eyebrow">Where it runs</p>
            <p className="nrpm-heading">One Ray cluster, started three ways</p>
          </div>
          <div className="nrpm-seg" role="group" aria-label="Platform">
            {PLATFORMS.map((entry) => (
              <button
                key={entry.id}
                type="button"
                aria-pressed={entry.id === platformId}
                onClick={() => choosePlatform(entry.id)}
              >
                {entry.label}
              </button>
            ))}
          </div>
          <button type="button" className="nrpm-play" onClick={togglePlay}>
            <span className="nrpm-play__icon" aria-hidden="true">
              {playIcon}
            </span>
            {playLabel}
          </button>
        </div>
        <ol className="nrpm-steps" aria-label={`How the training job starts on ${platform.label}`}>
          {steps.map((entry, index) => (
            <li key={`${platform.id}-${entry.title}`}>
              <button
                type="button"
                className={`nrpm-step${index < step ? " is-done" : ""}`}
                aria-current={index === step ? "step" : undefined}
                onClick={() => chooseStep(index)}
              >
                <span className="nrpm-step__num" aria-hidden="true">
                  {index + 1}
                </span>
                {entry.title}
              </button>
            </li>
          ))}
        </ol>
        <div className="nrpm-canvas">
          <svg className="nrpm-svg" viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} role="img" aria-label={platform.aria}>
            {(Object.keys(ARROW_PATHS) as ArrowId[])
              .filter((id) => id in platform.arrows)
              .map((id) => {
                const points = ARROW_PATHS[id];
                const label = platform.arrows[id];
                const at = ARROW_LABEL_AT[id];
                return (
                  <g key={id} className={`nrpm-arrow${arrowClass(id)}`}>
                    <path className="nrpm-arrow__line" d={pathData(points)} />
                    <polygon className="nrpm-arrow__head" points={arrowHead(points)} />
                    {label && at ? (
                      <text className="nrpm-arrow__label" x={at.x} y={at.y} textAnchor={at.anchor}>
                        {label}
                      </text>
                    ) : null}
                  </g>
                );
              })}

            <g className={`nrpm-part nrpm-you${partClass("you")}`}>
              <rect className="nrpm-box" x={BOX.you.x} y={BOX.you.y} width={BOX.you.w} height={BOX.you.h} rx={10} />
              <text className="nrpm-title" x={BOX.you.x + 12} y={BOX.you.y + 23}>
                {platform.you.title}
              </text>
              <text className="nrpm-sub nrpm-mono" x={BOX.you.x + 12} y={BOX.you.y + 42}>
                {platform.you.sub}
              </text>
            </g>
            {launcher("l1", platform.l1)}
            {platform.l2 ? launcher("l2", platform.l2) : null}

            <g className={`nrpm-part nrpm-frame${partClass("frame")}`}>
              <rect className="nrpm-frame__box" x={FRAME.x} y={FRAME.y} width={FRAME.w} height={FRAME.h} rx={14} />
              <text className="nrpm-frame__label" x={FRAME.x + 16} y={FRAME.y + 20}>
                {platform.frameLabel}
              </text>
              <text className="nrpm-frame__note" x={FRAME.x + FRAME.w - 16} y={FRAME.y + 20} textAnchor="end">
                {platform.frameNote}
              </text>
            </g>

            {CLUSTER_NODES.map((node) => {
              const box = BOX[node.id];
              const bar = node.id === "driver";
              const chipW = node.chip.length * 7 + 14;
              const chipX = bar ? box.x + box.w - chipW - 12 : box.x + 12;
              const chipY = bar ? box.y + 14 : box.y + box.h - 25;
              return (
                <g key={node.id} className={`nrpm-part nrpm-node nrpm-tone--${node.tone}${partClass(node.id)}`}>
                  <rect className="nrpm-box" x={box.x} y={box.y} width={box.w} height={box.h} rx={10} />
                  <text className="nrpm-title" x={box.x + 12} y={box.y + (bar ? 19 : 22)}>
                    {node.title}
                  </text>
                  {node.sub ? (
                    <text className="nrpm-sub" x={box.x + 12} y={box.y + (bar ? 36 : 39)}>
                      {node.sub}
                    </text>
                  ) : null}
                  <g className={`nrpm-chip${node.chip.startsWith("GPU") ? " nrpm-chip--gpu" : ""}`}>
                    <rect x={chipX} y={chipY} width={chipW} height={17} rx={4} />
                    <text x={chipX + chipW / 2} y={chipY + 12} textAnchor="middle">
                      {node.chip}
                    </text>
                  </g>
                </g>
              );
            })}

            {platform.id === "slurm" ? (
              <g className={`nrpm-part nrpm-idle${partClass("idle")}`}>
                {IDLE_GPUS.map((gpu, index) => (
                  <g key={gpu}>
                    <rect x={IDLE_X + index * 44} y={IDLE_Y} width={38} height={20} rx={4} />
                    <text x={IDLE_X + index * 44 + 19} y={IDLE_Y + 14} textAnchor="middle">
                      {`GPU ${gpu}`}
                    </text>
                  </g>
                ))}
                <text className="nrpm-idle__note" x={IDLE_X + IDLE_GPUS.length * 44 + 4} y={IDLE_Y + 14}>
                  idle
                </text>
              </g>
            ) : null}

            <g className={`nrpm-part nrpm-store${partClass("storage")}`}>
              <rect
                className="nrpm-box"
                x={BOX.storage.x}
                y={BOX.storage.y}
                width={BOX.storage.w}
                height={BOX.storage.h}
                rx={10}
              />
              <text className="nrpm-title" x={BOX.storage.x + 12} y={BOX.storage.y + 24}>
                {platform.storage.title}
              </text>
              <text className="nrpm-sub nrpm-mono" x={BOX.storage.x + 12} y={BOX.storage.y + 43}>
                {platform.storage.sub}
              </text>
              <line
                className="nrpm-store__rule"
                x1={BOX.storage.x + 12}
                y1={BOX.storage.y + 56}
                x2={BOX.storage.x + BOX.storage.w - 12}
                y2={BOX.storage.y + 56}
              />
              {platform.storage.lines.map((line, index) => (
                <text key={line} className="nrpm-sub" x={BOX.storage.x + 12} y={BOX.storage.y + 80 + index * 22}>
                  {line}
                </text>
              ))}
            </g>

            <g className={`nrpm-part nrpm-log${partClass("log")}`}>
              <rect className="nrpm-box" x={BOX.log.x} y={BOX.log.y} width={BOX.log.w} height={BOX.log.h} rx={10} />
              <text className="nrpm-title" x={BOX.log.x + 12} y={BOX.log.y + 24}>
                Driver log
              </text>
              <text className="nrpm-sub" x={BOX.log.x + 12} y={BOX.log.y + 43}>
                {platform.log.sub}
              </text>
              {platform.log.lines.map((line, index) => (
                <text key={line} className="nrpm-sub nrpm-mono nrpm-log__cmd" x={BOX.log.x + 12} y={BOX.log.y + 70 + index * 20}>
                  {line}
                </text>
              ))}
            </g>
          </svg>
        </div>
        <div className="nrpm-status" aria-live="polite">
          {active ? (
            <>
              <p className="nrpm-status__title">
                {`${step + 1}. ${active.title}`}
              </p>
              <p className="nrpm-status__text">{active.text}</p>
            </>
          ) : (
            <>
              <p className="nrpm-status__title">{platform.label}</p>
              <p className="nrpm-status__text">{platform.summary}</p>
            </>
          )}
        </div>
        <p className="nrpm-footnote">
          The Ray cluster's contents are the same on every platform. etcd, NATS, and the frontend are the driver's own
          processes; the other parts are Ray actors. Press Play, or pick a step, to see what starts each part.
        </p>
      </section>
    </div>
  );
}

export default NemoRLPlatformMap;
