/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Styles for NemoRLPlatformMap. NemoRLPlatformMap renders this itself, so a
 * page only renders <NemoRLPlatformMap />.
 *
 * Named *Styles.tsx deliberately: check_style_components.py guards CSS
 * template literals by that filename, so a stray backtick or interpolation
 * here fails the hook instead of the docs build.
 *
 * The palette and the box, chip, and button styles match NemoRLRound and
 * NemoRLLoop: NVIDIA green for Dynamo and the vLLM engines, amber for NeMo
 * RL's driver, loop, and trainer, violet for Ray and KubeRay, and slate for
 * Slurm and Docker, which only start the Ray cluster. When a step is
 * selected, the root gets nrpm--focus, and every part that the step doesn't
 * name dims. Fern sets the dark theme as a .dark class on the root element.
 */
const NEMO_RL_PLATFORM_MAP_CSS = `
.nrpm {
  --nrpm-text: #1a1a1a;
  --nrpm-muted: #5a6572;
  --nrpm-faint: #9ca3af;
  --nrpm-rule: rgba(0, 0, 0, 0.12);
  --nrpm-surface: #ffffff;
  --nrpm-panel: #fafafa;
  --nrpm-dot: rgba(0, 0, 0, 0.1);
  --nrpm-wire: #b6bcc4;
  --nrpm-green: #76b900;
  --nrpm-green-ink: #3f6600;
  --nrpm-green-tint: #f4f9e8;
  --nrpm-amber: #d97706;
  --nrpm-amber-ink: #92400e;
  --nrpm-amber-tint: #fef5e7;
  --nrpm-violet: #7c3aed;
  --nrpm-violet-ink: #5b21b6;
  --nrpm-violet-tint: #f5f3ff;
  --nrpm-slate: #475569;
  --nrpm-slate-ink: #334155;
  --nrpm-slate-tint: #f1f5f9;
  container-type: inline-size;
  margin: 1.5rem 0 2rem;
  color: var(--nrpm-text);
  font-size: 15px;
  line-height: 1.55;
}

.dark .nrpm {
  --nrpm-text: #eeeeee;
  --nrpm-muted: #a3a9b1;
  --nrpm-faint: #6b7280;
  --nrpm-rule: rgba(255, 255, 255, 0.14);
  --nrpm-surface: #141414;
  --nrpm-panel: #0a0a0a;
  --nrpm-dot: rgba(255, 255, 255, 0.09);
  --nrpm-wire: #4b5563;
  --nrpm-green: #76b900;
  --nrpm-green-ink: #a6dc4f;
  --nrpm-green-tint: #121a07;
  --nrpm-amber: #f59e0b;
  --nrpm-amber-ink: #fbbf24;
  --nrpm-amber-tint: #1f1405;
  --nrpm-violet: #a78bfa;
  --nrpm-violet-ink: #c4b5fd;
  --nrpm-violet-tint: #17122b;
  --nrpm-slate: #94a3b8;
  --nrpm-slate-ink: #cbd5e1;
  --nrpm-slate-tint: #111820;
}

.nrpm *,
.nrpm *::before,
.nrpm *::after {
  box-sizing: border-box;
}

.nrpm-world {
  border: 1px solid var(--nrpm-rule);
  border-radius: 12px;
  background: var(--nrpm-surface);
  overflow: hidden;
}

.nrpm-world__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
  padding: 14px 16px 10px;
}

.nrpm-intro {
  flex: 1 1 220px;
  min-width: 0;
}

.nrpm-eyebrow {
  margin: 0;
  color: var(--nrpm-muted);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.nrpm-heading {
  margin: 2px 0 0;
  color: var(--nrpm-text);
  font-size: 17px;
  font-weight: 700;
  line-height: 1.35;
}

/* ---- Platform toggle and Play ---- */

.nrpm-seg {
  display: inline-flex;
  flex-wrap: wrap;
  padding: 2px;
  border: 1px solid var(--nrpm-rule);
  border-radius: 999px;
  background: var(--nrpm-panel);
}

.nrpm-seg button {
  margin: 0;
  padding: 5px 12px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--nrpm-muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.2;
  cursor: pointer;
  transition: background-color 0.2s ease, color 0.2s ease;
}

.nrpm-seg button:hover {
  color: var(--nrpm-text);
}

.nrpm-seg button[aria-pressed="true"] {
  background: var(--nrpm-violet-tint);
  color: var(--nrpm-violet-ink);
  box-shadow: inset 0 0 0 1px var(--nrpm-violet);
}

.nrpm-play {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  padding: 7px 16px;
  border: 1px solid var(--nrpm-green);
  border-radius: 999px;
  background: var(--nrpm-green);
  color: #000000;
  font: inherit;
  font-size: 14px;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
  cursor: pointer;
  transition: filter 0.15s ease;
}

.nrpm-play:hover {
  filter: brightness(1.08);
}

.nrpm-play__icon {
  display: inline-block;
  width: 1em;
  text-align: center;
}

/* ---- Step pills ---- */

.nrpm-steps {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 0;
  padding: 0 16px 12px;
  list-style: none;
}

.nrpm-steps li {
  margin: 0;
  padding: 0;
}

.nrpm-step {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  padding: 4px 11px 4px 5px;
  border: 1px solid var(--nrpm-rule);
  border-radius: 999px;
  background: var(--nrpm-surface);
  color: var(--nrpm-muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.3;
  cursor: pointer;
  transition: border-color 0.2s ease, background-color 0.2s ease, color 0.2s ease;
}

.nrpm-step:hover {
  border-color: var(--nrpm-green);
  color: var(--nrpm-text);
}

.nrpm-step__num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  border-radius: 999px;
  background: var(--nrpm-panel);
  color: var(--nrpm-muted);
  font-size: 11.5px;
  font-weight: 700;
}

.nrpm-step.is-done .nrpm-step__num {
  background: var(--nrpm-green-tint);
  color: var(--nrpm-green-ink);
}

.nrpm-step[aria-current="step"] {
  border-color: var(--nrpm-green);
  background: var(--nrpm-green-tint);
  color: var(--nrpm-green-ink);
}

.nrpm-step[aria-current="step"] .nrpm-step__num {
  background: var(--nrpm-green);
  color: #000000;
}

.nrpm-seg button:focus-visible,
.nrpm-play:focus-visible,
.nrpm-step:focus-visible {
  outline: 2px solid var(--nrpm-green);
  outline-offset: 2px;
}

/* ---- Canvas ---- */

.nrpm-canvas {
  border-top: 1px solid var(--nrpm-rule);
  border-bottom: 1px solid var(--nrpm-rule);
  background-color: var(--nrpm-panel);
  background-image: radial-gradient(var(--nrpm-dot) 0.9px, transparent 0.9px);
  background-size: 14px 14px;
  overflow-x: auto;
}

.nrpm-svg {
  display: block;
  width: 100%;
  min-width: 640px;
  height: auto;
  font-family: inherit;
}

/* ---- Parts ---- */

.nrpm-part {
  transition: opacity 0.3s ease;
}

.nrpm--focus .nrpm-part.is-dim {
  opacity: 0.3;
}

.nrpm-part.is-gone {
  opacity: 0.14;
}

.nrpm-box {
  fill: var(--nrpm-surface);
  stroke: var(--nrpm-faint);
  stroke-width: 1.5;
  transition: stroke-width 0.25s ease;
}

.nrpm-tone--amber .nrpm-box {
  stroke: var(--nrpm-amber);
}

.nrpm-tone--green .nrpm-box {
  stroke: var(--nrpm-green);
}

.nrpm-tone--violet .nrpm-box {
  fill: var(--nrpm-violet-tint);
  stroke: var(--nrpm-violet);
}

.nrpm-tone--slate .nrpm-box {
  fill: var(--nrpm-slate-tint);
  stroke: var(--nrpm-slate);
}

.nrpm-part.is-on .nrpm-box {
  stroke-width: 2.75;
}

.nrpm-you .nrpm-box,
.nrpm-store .nrpm-box,
.nrpm-log .nrpm-box {
  stroke: var(--nrpm-muted);
}

.nrpm-title {
  fill: var(--nrpm-text);
  font-size: 14.5px;
  font-weight: 700;
}

.nrpm-sub {
  fill: var(--nrpm-muted);
  font-size: 11.5px;
}

.nrpm-mono {
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 11px;
}

.nrpm-tone--violet .nrpm-title {
  fill: var(--nrpm-violet-ink);
}

.nrpm-tone--slate .nrpm-title {
  fill: var(--nrpm-slate-ink);
}

.nrpm-log__cmd {
  fill: var(--nrpm-text);
}

.nrpm-store__rule {
  stroke: var(--nrpm-rule);
  stroke-width: 1;
}

.nrpm-chip rect {
  fill: var(--nrpm-panel);
  stroke: var(--nrpm-faint);
  stroke-width: 1;
}

.nrpm-chip text {
  fill: var(--nrpm-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.04em;
}

.nrpm-tone--amber .nrpm-chip--gpu rect {
  fill: var(--nrpm-amber);
  stroke: var(--nrpm-amber);
}

.nrpm-tone--green .nrpm-chip--gpu rect {
  fill: var(--nrpm-green);
  stroke: var(--nrpm-green);
}

.nrpm-chip--gpu text {
  fill: #000000;
}

/* ---- The Ray cluster ---- */

.nrpm-frame__box {
  fill: var(--nrpm-violet-tint);
  fill-opacity: 0.6;
  stroke: var(--nrpm-violet);
  stroke-width: 1.5;
  transition: stroke-width 0.25s ease;
}

.nrpm-frame.is-on .nrpm-frame__box {
  stroke-width: 3;
}

.nrpm-frame.is-gone .nrpm-frame__box {
  stroke-dasharray: 7 6;
}

.nrpm-frame__label {
  fill: var(--nrpm-violet-ink);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
}

.nrpm-frame__note {
  fill: var(--nrpm-muted);
  font-size: 11.5px;
  font-style: italic;
}

.nrpm-idle rect {
  fill: none;
  stroke: var(--nrpm-faint);
  stroke-width: 1;
  stroke-dasharray: 3 3;
}

.nrpm-idle text {
  fill: var(--nrpm-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 9px;
  font-weight: 700;
}

.nrpm-idle .nrpm-idle__note {
  font-family: inherit;
  font-size: 11.5px;
  font-style: italic;
  font-weight: 400;
}

/* ---- Arrows ---- */

.nrpm-arrow {
  transition: opacity 0.3s ease;
}

.nrpm-arrow__line {
  fill: none;
  stroke: var(--nrpm-wire);
  stroke-width: 1.75;
  stroke-linecap: round;
}

.nrpm-arrow__head {
  fill: var(--nrpm-wire);
}

.nrpm-arrow__label {
  fill: var(--nrpm-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10.5px;
  font-weight: 700;
}

.nrpm-arrow.is-on .nrpm-arrow__line {
  stroke: var(--nrpm-green);
  stroke-width: 2.5;
  stroke-dasharray: 6 5;
  animation: nrpm-flow 0.9s linear infinite;
}

.nrpm-arrow.is-on .nrpm-arrow__head {
  fill: var(--nrpm-green);
}

.nrpm-arrow.is-on .nrpm-arrow__label {
  fill: var(--nrpm-green-ink);
}

.nrpm--focus .nrpm-arrow.is-dim {
  opacity: 0.3;
}

@keyframes nrpm-flow {
  to {
    stroke-dashoffset: -22;
  }
}

/* ---- Text under the picture ---- */

.nrpm-status {
  min-height: 112px;
  padding: 12px 16px 4px;
}

.nrpm-status__title {
  margin: 0;
  color: var(--nrpm-text);
  font-size: 15px;
  font-weight: 700;
}

.nrpm-status__text {
  margin: 4px 0 0;
  color: var(--nrpm-text);
  font-size: 14.5px;
}

.nrpm-status code {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--nrpm-panel);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 0.86em;
}

.nrpm-footnote {
  margin: 0;
  padding: 0 16px 14px;
  color: var(--nrpm-muted);
  font-size: 12.5px;
}

@container (max-width: 560px) {
  .nrpm-world__head {
    align-items: flex-start;
  }

  .nrpm-seg button {
    padding: 5px 10px;
    font-size: 12.5px;
  }

  .nrpm-status {
    min-height: 150px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .nrpm-part,
  .nrpm-arrow,
  .nrpm-box,
  .nrpm-frame__box,
  .nrpm-seg button,
  .nrpm-step,
  .nrpm-play {
    transition: none;
  }

  .nrpm-arrow.is-on .nrpm-arrow__line {
    animation: none;
    stroke-dasharray: none;
  }
}
`;

export function NemoRLPlatformMapStyles() {
  return <style dangerouslySetInnerHTML={{ __html: NEMO_RL_PLATFORM_MAP_CSS }} />;
}

export default NemoRLPlatformMapStyles;
