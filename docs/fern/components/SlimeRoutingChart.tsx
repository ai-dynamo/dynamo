/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SlimeRoutingChart — KV-aware routing against round-robin on Slime's
 * multi-turn ReTool example, step by step: the prompt tokens that the engines
 * computed, and how long each rollout took.
 *
 * The numbers come from two 10-step ReTool runs on Dynamo 1.6.1 that differ
 * only in the frontend's router mode: four 1-GPU SGLang engines with page
 * size 16 and KV events, the same problems in every step, Qwen3-4B. They are
 * the per-step totals from the runs' turn logs (prompt tokens minus the ones
 * served from the prefix cache) and Slime's rollout times. The page's
 * <llms-only> table repeats them; keep the two in step.
 *
 * Each step is one hover and keyboard-focus target that shows both values.
 * The table under the charts gives every value without hovering.
 *
 * WHY "use client": it keeps the hovered step. The server renders the charts
 * with no step selected.
 *
 * The CSS lives in SlimeRoutingChartStyles.tsx, where check_style_components.py
 * guards it. The page-usage example is in README.md.
 */
"use client";

import { useState } from "react";

import { SlimeRoutingChartStyles } from "./SlimeRoutingChartStyles";

type Panel = {
  id: string;
  title: string;
  unit: string;
  max: number;
  ticks: readonly number[];
  kv: readonly number[];
  rr: readonly number[];
  tick: (value: number) => string;
  value: (value: number) => string;
  total: (values: readonly number[]) => string;
  note: string;
};

const STEPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] as const;

const millions = (value: number) => `${(value / 1e6).toFixed(2)}M`;
const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);

const PANELS: readonly Panel[] = [
  {
    id: "prefill",
    title: "Prompt tokens computed",
    unit: "Per step, after the prefix cache",
    max: 1.5e6,
    ticks: [0, 0.5e6, 1e6, 1.5e6],
    kv: [553429, 527268, 603098, 581199, 517125, 628822, 545342, 528590, 560068, 611917],
    rr: [1039164, 994470, 1231040, 1151896, 1001031, 1049508, 981043, 943883, 1010831, 1049584],
    tick: (value) => (value === 0 ? "0" : `${value / 1e6}M`),
    value: millions,
    total: (values) => millions(sum(values)),
    note: "10 steps: 5.66M with KV-aware routing, 10.45M with round-robin.",
  },
  {
    id: "rollout",
    title: "Rollout time",
    unit: "Per step, in seconds",
    max: 150,
    ticks: [0, 50, 100, 150],
    kv: [77.4, 115.6, 114.4, 91.7, 98.0, 94.9, 107.4, 66.2, 113.0, 106.5],
    rr: [84.7, 117.7, 105.2, 133.9, 130.0, 81.3, 107.3, 72.8, 142.1, 71.8],
    tick: (value) => `${value}`,
    value: (value) => `${Math.round(value)} s`,
    total: (values) => `${Math.round(sum(values)).toLocaleString("en-US")} s`,
    note: "10 steps: 985 s with KV-aware routing, 1,047 s with round-robin. Which router is faster changes from step to step.",
  },
];

const SERIES = [
  { key: "kv", label: "KV-aware" },
  { key: "rr", label: "Round-robin" },
] as const;

type Active = { panel: string; step: number } | null;

function percent(value: number, max: number) {
  return `${Math.min(100, (value / max) * 100).toFixed(2)}%`;
}

function tipPlacement(step: number) {
  if (step === 0) {
    return "slrc-tip--start";
  }
  if (step === STEPS.length - 1) {
    return "slrc-tip--end";
  }
  return "slrc-tip--middle";
}

function ChartPanel({
  panel,
  active,
  setActive,
}: {
  panel: Panel;
  active: Active;
  setActive: (next: Active) => void;
}) {
  const titleId = `slrc-${panel.id}-title`;
  return (
    <section className="slrc-panel" aria-labelledby={titleId}>
      <p className="slrc-panel__title" id={titleId}>
        {panel.title}
      </p>
      <p className="slrc-panel__unit">{panel.unit}</p>
      <div className="slrc-plot">
        <div className="slrc-yaxis" aria-hidden="true">
          {panel.ticks.map((tick) => (
            <span className="slrc-yaxis__tick" key={tick} style={{ bottom: percent(tick, panel.max) }}>
              {panel.tick(tick)}
            </span>
          ))}
        </div>
        <div className="slrc-area">
          {panel.ticks.slice(1).map((tick) => (
            <span className="slrc-gridline" key={tick} style={{ bottom: percent(tick, panel.max) }} aria-hidden="true" />
          ))}
          <div className="slrc-groups" role="list" aria-label={`${panel.title}, ${panel.unit.toLowerCase()}`}>
            {STEPS.map((step) => {
              const isActive = active?.panel === panel.id && active.step === step;
              const kv = panel.kv[step];
              const rr = panel.rr[step];
              const label = `Step ${step}: ${panel.value(kv)} with KV-aware routing, ${panel.value(rr)} with round-robin`;
              return (
                <div
                  className={`slrc-group${isActive ? " slrc-group--active" : ""}`}
                  key={step}
                  role="listitem"
                  tabIndex={0}
                  aria-label={label}
                  onMouseEnter={() => setActive({ panel: panel.id, step })}
                  onMouseLeave={() => setActive(null)}
                  onFocus={() => setActive({ panel: panel.id, step })}
                  onBlur={() => setActive(null)}
                >
                  <span className="slrc-bar slrc-bar--kv" style={{ height: percent(kv, panel.max) }} />
                  <span className="slrc-bar slrc-bar--rr" style={{ height: percent(rr, panel.max) }} />
                  {isActive ? (
                    <span className={`slrc-tip ${tipPlacement(step)}`} aria-hidden="true">
                      <span className="slrc-tip__title">Step {step}</span>
                      {SERIES.map((series) => (
                        <span className={`slrc-tip__row slrc-tip__row--${series.key}`} key={series.key}>
                          <span className="slrc-tip__key" />
                          <span className="slrc-tip__value">{panel.value(series.key === "kv" ? kv : rr)}</span>
                          <span className="slrc-tip__label">{series.label}</span>
                        </span>
                      ))}
                    </span>
                  ) : null}
                </div>
              );
            })}
          </div>
        </div>
        <div className="slrc-xaxis" aria-hidden="true">
          {STEPS.map((step) => (
            <span className="slrc-xaxis__tick" key={step}>
              {step}
            </span>
          ))}
        </div>
        <div className="slrc-xaxis__title" aria-hidden="true">
          Step
        </div>
      </div>
      <p className="slrc-panel__note">{panel.note}</p>
    </section>
  );
}

export function SlimeRoutingChart() {
  const [active, setActive] = useState<Active>(null);
  return (
    <figure className="slrc">
      <SlimeRoutingChartStyles />
      <div className="slrc-legend">
        {SERIES.map((series) => (
          <span className={`slrc-key slrc-key--${series.key}`} key={series.key}>
            <span className="slrc-swatch" aria-hidden="true" />
            {series.label}
          </span>
        ))}
      </div>
      <div className="slrc-panels">
        {PANELS.map((panel) => (
          <ChartPanel panel={panel} active={active} setActive={setActive} key={panel.id} />
        ))}
      </div>
      <details className="slrc-table">
        <summary>Numbers for each step</summary>
        <div className="slrc-table__scroll">
          <table>
            <thead>
              <tr>
                <td />
                {PANELS.map((panel) => (
                  <th scope="colgroup" colSpan={SERIES.length} key={panel.id}>
                    {panel.title}
                  </th>
                ))}
              </tr>
              <tr>
                <th scope="col">Step</th>
                {PANELS.flatMap((panel) =>
                  SERIES.map((series) => (
                    <th scope="col" key={`${panel.id}-${series.key}`}>
                      {series.label}
                    </th>
                  )),
                )}
              </tr>
            </thead>
            <tbody>
              {STEPS.map((step) => (
                <tr key={step}>
                  <td>{step}</td>
                  <td>{PANELS[0].value(PANELS[0].kv[step])}</td>
                  <td>{PANELS[0].value(PANELS[0].rr[step])}</td>
                  <td>{PANELS[1].value(PANELS[1].kv[step])}</td>
                  <td>{PANELS[1].value(PANELS[1].rr[step])}</td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td>Total</td>
                {PANELS.flatMap((panel) =>
                  SERIES.map((series) => (
                    <td key={`${panel.id}-${series.key}`}>{panel.total(series.key === "kv" ? panel.kv : panel.rr)}</td>
                  )),
                )}
              </tr>
            </tfoot>
          </table>
        </div>
      </details>
    </figure>
  );
}

export default SlimeRoutingChart;
