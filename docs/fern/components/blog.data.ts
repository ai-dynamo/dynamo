/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { isVersionAtLeast } from "./docsHref";

export interface BlogArticle {
  title: string;
  description: string;
  /** Version-neutral site path; VersionedLink adds the reader's locale and version. */
  href: string;
  /** First published docs version whose digest contains this article. */
  minVersion: string;
  date: string;
  readTime: string;
  category: string;
  art: string;
}

export const ARTICLES: readonly BlogArticle[] = [
  {
    title: "Build Tool-Calling Parsers in Rust with AI Agents",
    description:
      "Build a Rust tool-calling parser with an AI agent, human-reviewed GOLDEN expectations, and reusable conformance tests.",
    href: "/dynamo/digest/build-tool-calling-parsers-in-rust-with-ai-agents",
    minVersion: "1.8.0",
    date: "November 19, 2026",
    readTime: "1 min read",
    category: "Engineering",
    art: "agents",
  },
  {
    title: "Planner Retune: Staying on the Pareto Frontier as Traffic Drifts",
    description:
      "Planner Retune replays recent traffic in AISim and applies better KV-router and Planner settings to a running deployment, with no restart.",
    href: "/dynamo/digest/planner-retune",
    minVersion: "1.8.0",
    date: "November 2026",
    readTime: "15 min read",
    category: "Engineering",
    art: "retune",
  },
  {
    title: "Benchmarking LLM Inference at Scale with AIPerf",
    description:
      "AIPerf, the successor to GenAI-Perf: a multiprocess load generator that measures the server, not the client, from a first vLLM run to shaped traffic.",
    href: "/dynamo/digest/aiperf-benchmarking",
    minVersion: "1.7.0",
    date: "September 18, 2026",
    readTime: "1 min read",
    category: "Benchmarking",
    art: "aiperf",
  },
  {
    title: "When to use EPD Disaggregation for Multimodal Serving",
    description:
      "A guide to when splitting the vision encoder off from prefill and decode pays off in multimodal serving, and when it does not.",
    href: "/dynamo/digest/epd-disaggregation-multimodal",
    minVersion: "1.6.0",
    date: "September 9, 2026",
    readTime: "2 min read",
    category: "Multimodal",
    art: "encoder",
  },
  {
    title: "Dynamo Agent Optimization Skills",
    description:
      "A skillpack that turns coding agents into disciplined performance engineers: objective functions, experimental discipline, and inference domain knowledge.",
    href: "/dynamo/digest/agent-optimization-skills",
    minVersion: "1.5.0",
    date: "August 21, 2026",
    readTime: "2 min read",
    category: "Agentic AI",
    art: "hillclimb",
  },
  {
    title: "DynoSim: Simulating the Pareto Frontier",
    description:
      "Explore serving configurations with a workload-driven Dynamo simulator before committing scarce GPU time to cluster validation.",
    href: "/dynamo/digest/dynosim-pareto-frontier",
    minVersion: "1.2.0",
    date: "May 29, 2026",
    readTime: "1 min read",
    category: "Simulation",
    art: "frontier",
  },
  {
    title: "NVIDIA Dynamo Snapshot: Fast Startup for Inference Workloads on Kubernetes",
    description:
      "See how checkpoint and restore techniques bring warm inference workers online in seconds instead of minutes.",
    href: "/dynamo/digest/dynamo-snapshot-fast-startup",
    minVersion: "1.2.0",
    date: "May 28, 2026",
    readTime: "1 min read",
    category: "Kubernetes",
    art: "snapshot",
  },
  {
    title: "Dynamo Day 0 Support for TokenSpeed",
    description:
      "A launch note on TokenSpeed, its scheduler and kernel work, and the first Dynamo backend integration.",
    href: "/dynamo/digest/tokenspeed-day-0",
    minVersion: "1.1.1",
    date: "May 6, 2026",
    readTime: "1 min read",
    category: "Ecosystem",
    art: "tokens",
  },
  {
    title: "Streaming Tokens and Tools: Multi-Turn Agentic Harness Support in Dynamo",
    description:
      "Lessons from running Claude Code, Codex, and OpenClaw against Dynamo, from prompt stability to streaming tool dispatch.",
    href: "/dynamo/digest/agentic-harnesses",
    minVersion: "1.1.1",
    date: "April 30, 2026",
    readTime: "18 min read",
    category: "Agentic AI",
    art: "agents",
  },
  {
    title: "Full-Stack Optimizations for Agentic Inference with Dynamo",
    description:
      "How the frontend API, KV router, and cache-management layers work together for long-running agentic workloads.",
    href: "/dynamo/digest/agentic-inference",
    minVersion: "1.1.1",
    date: "March 2026",
    readTime: "16 min read",
    category: "Architecture",
    art: "stack",
  },
  {
    title: "Flash Indexer: A Story of Inter-Galactic KV Routing",
    description:
      "The six design iterations behind a concurrent global KV index capable of sustaining more than 100 million operations per second.",
    href: "/dynamo/digest/flash-indexer",
    minVersion: "1.1.1",
    date: "February 23, 2026",
    readTime: "13 min read",
    category: "Engineering",
    art: "indexer",
  },
];

/** Articles published in the docs version the pathname is browsing. */
export function filterArticlesForPathname(
  pathname: string,
  currentVersion: string,
  articles: readonly BlogArticle[] = ARTICLES,
): BlogArticle[] {
  return articles.filter((article) => isVersionAtLeast(pathname, article.minVersion, currentVersion));
}
