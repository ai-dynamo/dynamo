/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Styles for SlimeClusterMap. SlimeClusterMap renders this itself, so a page
 * only renders <SlimeClusterMap />.
 *
 * Named *Styles.tsx deliberately: check_style_components.py guards CSS
 * template literals by that filename, so a stray backtick or interpolation
 * here fails the hook instead of the docs build.
 *
 * The palette matches SlimeIntegrationMapStyles: NVIDIA green for Dynamo and
 * inference, amber for Slime and training, violet for Ray and KubeRay, and
 * slate gray for Kubernetes itself. Every box takes its owner's color through
 * the slclu-own classes, so the overview reads without a selection. A
 * selection sets --slclu-lens on the root from its lens class, green for the
 * DynamoGraphDeployment and violet for the RayJob. The step numbers, the
 * outlines of the parts a step reaches, and the step list take that color,
 * the arrows keep their own, and every part outside the selection is blurred
 * and darkened. The diagram's sizes are viewBox units, which render at about
 * half their size. Fern sets the dark theme as a .dark class on the root
 * element.
 */
const SLIME_CLUSTER_MAP_CSS = `
.slclu {
  --slclu-text: #1a1a1a;
  --slclu-muted: #5a6572;
  --slclu-rule: rgba(0, 0, 0, 0.12);
  --slclu-frame: #d7dce1;
  --slclu-surface: #ffffff;
  --slclu-panel: #fafafa;
  --slclu-green: #76b900;
  --slclu-green-ink: #3f6600;
  --slclu-green-tint: #f4f9e8;
  --slclu-amber: #d97706;
  --slclu-amber-ink: #92400e;
  --slclu-amber-tint: #fef5e7;
  --slclu-violet: #7c3aed;
  --slclu-violet-ink: #5b21b6;
  --slclu-violet-tint: #f5f3ff;
  --slclu-slate: #64748b;
  --slclu-slate-ink: #374151;
  --slclu-slate-tint: #f2f4f7;
  --slclu-lens: var(--slclu-green);
  --slclu-lens-ink: var(--slclu-green-ink);
  --slclu-lens-tint: var(--slclu-green-tint);
  --slclu-lens-on: #000000;
  --slclu-travel: 1.1s;
  --slclu-arrive: 1.1s;
  position: relative;
  margin: 1.5rem 0 2rem;
  color: var(--slclu-text);
  font-size: 15px;
  line-height: 1.55;
}

.dark .slclu {
  --slclu-text: #eeeeee;
  --slclu-muted: #a3a9b1;
  --slclu-rule: rgba(255, 255, 255, 0.14);
  --slclu-frame: #2e3338;
  --slclu-surface: #141414;
  --slclu-panel: #0c0c0c;
  --slclu-green-ink: #a6dc4f;
  --slclu-green-tint: #121a07;
  --slclu-amber: #f59e0b;
  --slclu-amber-ink: #fbbf24;
  --slclu-amber-tint: #1f1405;
  --slclu-violet: #a78bfa;
  --slclu-violet-ink: #c4b5fd;
  --slclu-violet-tint: #17122b;
  --slclu-slate: #8b96a5;
  --slclu-slate-ink: #cbd5e1;
  --slclu-slate-tint: #161a20;
}

.slclu *,
.slclu *::before,
.slclu *::after {
  box-sizing: border-box;
}

.slclu--violet {
  --slclu-lens: var(--slclu-violet);
  --slclu-lens-ink: var(--slclu-violet-ink);
  --slclu-lens-tint: var(--slclu-violet-tint);
  --slclu-lens-on: #ffffff;
}

.dark .slclu--violet {
  --slclu-lens-on: #000000;
}

/* Owner colors. Boxes and objects each carry one of these. */

.slclu-own--dynamo {
  --slclu-own: var(--slclu-green);
  --slclu-own-ink: var(--slclu-green-ink);
  --slclu-own-tint: var(--slclu-green-tint);
}

.slclu-own--slime {
  --slclu-own: var(--slclu-amber);
  --slclu-own-ink: var(--slclu-amber-ink);
  --slclu-own-tint: var(--slclu-amber-tint);
}

.slclu-own--kuberay {
  --slclu-own: var(--slclu-violet);
  --slclu-own-ink: var(--slclu-violet-ink);
  --slclu-own-tint: var(--slclu-violet-tint);
}

.slclu-own--kubernetes {
  --slclu-own: var(--slclu-slate);
  --slclu-own-ink: var(--slclu-slate-ink);
  --slclu-own-tint: var(--slclu-slate-tint);
}

/* ---- The two objects to follow ---- */

.slclu-picks {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 10px;
  margin: 0 0 12px;
}

.slclu-pick {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin: 0;
  padding: 5px 14px 5px 11px;
  border: 1px solid var(--slclu-pick);
  border-radius: 999px;
  background: var(--slclu-surface);
  color: var(--slclu-pick-ink);
  font: inherit;
  font-size: 13.5px;
  font-weight: 700;
  line-height: 1.3;
  cursor: pointer;
  transition: background-color 0.2s ease, color 0.2s ease;
}

.slclu-pick--green {
  --slclu-pick: var(--slclu-green);
  --slclu-pick-ink: var(--slclu-green-ink);
  --slclu-pick-tint: var(--slclu-green-tint);
  --slclu-pick-on: #000000;
}

.slclu-pick--violet {
  --slclu-pick: var(--slclu-violet);
  --slclu-pick-ink: var(--slclu-violet-ink);
  --slclu-pick-tint: var(--slclu-violet-tint);
  --slclu-pick-on: #ffffff;
}

.dark .slclu-pick--violet {
  --slclu-pick-on: #000000;
}

.slclu-pick:hover {
  background: var(--slclu-pick-tint);
}

.slclu-pick[aria-pressed="true"] {
  background: var(--slclu-pick);
  color: var(--slclu-pick-on);
}

.slclu-pick:focus-visible {
  outline: 2px solid var(--slclu-pick);
  outline-offset: 2px;
}

.slclu-pick__icon {
  font-size: 10px;
}

.slclu-picks__hint {
  color: var(--slclu-muted);
  font-size: 13px;
}

/* ---- Diagram ---- */

.slclu-stage {
  border: 1px solid var(--slclu-rule);
  border-radius: 12px;
  background: var(--slclu-surface);
  overflow-x: auto;
}

.slclu-svg {
  display: block;
  width: 100%;
  min-width: 600px;
  height: auto;
  font-family: inherit;
}

.slclu-frame {
  fill: var(--slclu-panel);
  stroke: var(--slclu-frame);
  stroke-width: 1.3;
}

.slclu-t--own {
  fill: var(--slclu-own-ink);
}

.slclu-t--text {
  fill: var(--slclu-text);
}

.slclu-t--muted {
  fill: var(--slclu-muted);
}

.slclu-t--green {
  fill: var(--slclu-green-ink);
}

.slclu-t--amber {
  fill: var(--slclu-amber-ink);
}

.slclu-t--violet {
  fill: var(--slclu-violet-ink);
}

.slclu-t--caps {
  letter-spacing: 0.05em;
}

/* Everything that a selection can push into the background. */
.slclu-card,
.slclu-object,
.slclu-line,
.slclu-line-label {
  transition: opacity 0.35s ease, filter 0.35s ease;
}

.slclu .is-dim {
  opacity: 0.25;
  filter: blur(2.6px) grayscale(0.85);
}

.slclu-card__bg {
  stroke: var(--slclu-own);
  stroke-width: 1.5;
  transition: stroke 0.25s ease, stroke-width 0.25s ease;
}

.slclu-card--operator .slclu-card__bg,
.slclu-card--zone .slclu-card__bg,
.slclu-card--part .slclu-card__bg {
  fill: var(--slclu-own-tint);
}

.slclu-card--pod .slclu-card__bg,
.slclu-card--serve .slclu-card__bg,
.slclu-card--storage .slclu-card__bg {
  fill: var(--slclu-surface);
}

.slclu-card--zone .slclu-card__bg {
  stroke-opacity: 0.75;
}

.slclu-card--pod .slclu-card__bg {
  stroke-opacity: 0.35;
}

.slclu-card--storage .slclu-card__bg {
  stroke-opacity: 0.7;
}

/* The outline around the two workers. */
.slclu-card--group .slclu-card__bg {
  fill: none;
  stroke-opacity: 0.6;
  stroke-width: 1.2;
  stroke-dasharray: 5 5;
}

.slclu-card__accent {
  fill: var(--slclu-amber);
}

.slclu-card__halo {
  fill: none;
  stroke: var(--slclu-lens);
  stroke-width: 12;
  opacity: 0;
  transition: opacity 0.25s ease;
}

.slclu-card.is-lit .slclu-card__bg,
.slclu-card.is-pulse .slclu-card__bg {
  stroke: var(--slclu-lens);
  stroke-opacity: 1;
  stroke-width: 3;
}

.slclu-card.is-lit .slclu-card__halo {
  opacity: 0.18;
}

.slclu-card.is-pulse .slclu-card__halo {
  opacity: 0.24;
}

.slclu-card.is-pulse .slclu-card__bg,
.slclu-card.is-pulse .slclu-card__halo {
  transition-delay: var(--slclu-arrive);
}

.slclu-tag rect {
  fill: var(--slclu-surface);
}

.slclu-card--serve .slclu-tag rect {
  fill: var(--slclu-own-tint);
}

.slclu-tag text {
  fill: var(--slclu-own-ink);
  font-weight: 700;
}

.slclu-object rect {
  fill: var(--slclu-surface);
  stroke: var(--slclu-own);
  stroke-opacity: 0.45;
  stroke-width: 1;
  transition: stroke 0.2s ease, stroke-width 0.2s ease;
}

.slclu-object text {
  fill: var(--slclu-own-ink);
}

.slclu-object.is-lit rect,
.slclu-object.is-pulse rect {
  stroke: var(--slclu-lens);
  stroke-opacity: 1;
  stroke-width: 2.5;
}

/* Parts that a path creates or deletes: dashed and faint while they don't exist. */

.slclu-card,
.slclu-object {
  transform-box: fill-box;
  transform-origin: center;
}

.slclu-card.is-ghost,
.slclu-card.is-gone,
.slclu-object.is-ghost,
.slclu-object.is-gone {
  opacity: 0.22;
}

.slclu-card.is-ghost .slclu-card__bg,
.slclu-card.is-gone .slclu-card__bg,
.slclu-object.is-ghost rect,
.slclu-object.is-gone rect {
  fill: none;
  stroke-dasharray: 7 6;
}

.slclu-card.is-born,
.slclu-object.is-born {
  animation: slclu-born 0.55s cubic-bezier(0.2, 0.9, 0.3, 1.25) var(--slclu-arrive) both;
}

.slclu-card--zone.is-born,
.slclu-card--group.is-born {
  animation: slclu-fade-in 0.6s ease-out var(--slclu-arrive) both;
}

.slclu .is-born.is-first {
  animation-delay: 0s;
}

.slclu-card.is-dying,
.slclu-object.is-dying {
  animation: slclu-dying 0.8s ease-in 0.3s both;
}

/* ---- The arrows that the overview always shows ---- */

.slclu-line path,
.slclu-hop path {
  fill: none;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.slclu-line__shaft {
  stroke-width: 2;
}

.slclu-line__head {
  stroke-width: 2;
}

.slclu-line--control .slclu-line__shaft {
  stroke-dasharray: 6 5;
}

.slclu-line--manage .slclu-line__shaft {
  stroke-dasharray: 5 5;
}

.slclu-line--green path,
.slclu-hop--green path {
  stroke: var(--slclu-green);
}

.slclu-line--amber path,
.slclu-hop--amber path {
  stroke: var(--slclu-amber);
}

.slclu-line--violet path,
.slclu-hop--violet path {
  stroke: var(--slclu-violet);
}

/* ---- A selection's path: its arrows light up in order ---- */

.slclu-flow__step,
.slclu-flow__mark {
  transition: opacity 0.2s ease;
}

.slclu-flow__step.is-faded,
.slclu-flow__mark.is-faded {
  opacity: 0.14;
}

.slclu-hop__shaft {
  stroke-width: 5;
  transition: stroke-width 0.2s ease;
}

.slclu-hop__head {
  stroke-width: 3.25;
}

.slclu-hop--control .slclu-hop__shaft,
.slclu-hop--manage .slclu-hop__shaft {
  stroke-dasharray: 8 7;
}

.slclu-flow__step.is-current .slclu-hop--data .slclu-hop__shaft {
  stroke-dasharray: 1 1;
  stroke-dashoffset: 1;
  animation: slclu-draw var(--slclu-travel) linear var(--slclu-at) both;
}

.slclu-flow__step.is-current .slclu-hop--control .slclu-hop__shaft,
.slclu-flow__step.is-current .slclu-hop--manage .slclu-hop__shaft {
  animation: slclu-fade-in 0.4s ease-out var(--slclu-at) both;
}

.slclu-flow__step.is-current .slclu-hop__head {
  animation: slclu-fade-in 0.2s ease-out calc(var(--slclu-at) + var(--slclu-travel) - 0.15s) both;
}

.slclu-flow__step.is-active .slclu-hop__shaft {
  stroke-width: 6.5;
}

.slclu-flow__mark.is-current > * {
  animation: slclu-fade-in 0.3s ease-out 0.1s both;
}

.slclu-badge circle {
  fill: var(--slclu-lens);
  stroke: var(--slclu-surface);
  stroke-width: 3;
}

.slclu-badge text {
  fill: var(--slclu-lens-on);
  font-size: 16px;
  font-weight: 700;
}

.slclu-packet rect,
.slclu-packet circle {
  stroke: var(--slclu-surface);
  stroke-width: 2.5;
}

.slclu-packet--green rect,
.slclu-packet--green circle {
  fill: var(--slclu-green);
}

.slclu-packet--amber rect,
.slclu-packet--amber circle {
  fill: var(--slclu-amber);
}

.slclu-packet--violet rect,
.slclu-packet--violet circle {
  fill: var(--slclu-violet);
}

.slclu-packet text {
  fill: #000000;
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 14px;
  font-weight: 700;
}

.slclu-packet--violet text {
  fill: #ffffff;
}

.dark .slclu-packet--violet text {
  fill: #000000;
}

.slclu-packet--once {
  animation: slclu-packet-life calc(var(--slclu-travel) + 0.45s) linear both;
}

/* ---- Legend and panel ---- */

.slclu-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 18px;
  padding: 10px 2px 0;
  color: var(--slclu-muted);
  font-size: 12.5px;
}

.slclu-legend span {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.slclu-key {
  display: inline-block;
  width: 14px;
  height: 10px;
  border-radius: 3px;
}

.slclu-key--dynamo {
  border: 1.75px solid var(--slclu-green);
  background: var(--slclu-green-tint);
}

.slclu-key--slime {
  border: 1.75px solid var(--slclu-amber);
  background: var(--slclu-amber-tint);
}

.slclu-key--kuberay {
  border: 1.75px solid var(--slclu-violet);
  background: var(--slclu-violet-tint);
}

.slclu-key-line {
  width: 24px;
  height: 10px;
}

.slclu-key-line path {
  fill: none;
  stroke: var(--slclu-muted);
  stroke-width: 1.75;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.slclu-key-line--green path {
  stroke: var(--slclu-green);
}

.slclu-key-line--amber path {
  stroke: var(--slclu-amber);
}

.slclu-key-line--dashed path {
  stroke-dasharray: 4 3;
}

.slclu-panel {
  padding: 12px 2px 4px;
}

.slclu-panel.is-idle {
  padding: 0;
}

.slclu-panel__head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
}

.slclu-panel__title {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 8px;
  margin: 0;
  color: var(--slclu-text);
  font-size: 15px;
  font-weight: 700;
}

.slclu-panel__group {
  color: var(--slclu-lens-ink);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.slclu-panel__text {
  margin: 4px 0 0;
  color: var(--slclu-text);
  font-size: 14.5px;
}

.slclu-replay {
  flex: none;
  margin: 0;
  padding: 4px 12px;
  border: 1px solid var(--slclu-lens);
  border-radius: 999px;
  background: var(--slclu-surface);
  color: var(--slclu-lens-ink);
  font: inherit;
  font-size: 13px;
  font-weight: 700;
  line-height: 1.4;
  white-space: nowrap;
  cursor: pointer;
}

.slclu-replay:hover {
  background: var(--slclu-lens-tint);
}

.slclu-replay:focus-visible {
  outline: 2px solid var(--slclu-lens);
  outline-offset: 2px;
}

.slclu-steps {
  display: grid;
  gap: 2px;
  margin: 10px 0 0;
  padding: 0;
  list-style: none;
}

.slclu-steps li {
  margin: 0;
  padding: 0;
}

.slclu-step {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  width: 100%;
  margin: 0;
  padding: 5px 8px;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  color: var(--slclu-text);
  font: inherit;
  font-size: 14px;
  line-height: 1.5;
  text-align: left;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease, opacity 0.3s ease;
}

.slclu-step:hover,
.slclu-step.is-active,
.slclu-step.is-current {
  background: var(--slclu-lens-tint);
}

.slclu-step.is-current {
  border-color: var(--slclu-lens);
}

.slclu-step.is-upcoming {
  opacity: 0.5;
}

.slclu-step[aria-pressed="true"] {
  border-color: var(--slclu-lens);
}

.slclu-step:focus-visible {
  outline: 2px solid var(--slclu-lens);
  outline-offset: 1px;
}

.slclu-step__num {
  display: inline-grid;
  flex: none;
  place-items: center;
  width: 20px;
  height: 20px;
  margin-top: 1px;
  border-radius: 50%;
  background: var(--slclu-lens);
  color: var(--slclu-lens-on);
  font-size: 11.5px;
  font-weight: 700;
  line-height: 1;
}

@keyframes slclu-draw {
  to {
    stroke-dashoffset: 0;
  }
}

@keyframes slclu-fade-in {
  from {
    opacity: 0;
  }

  to {
    opacity: 1;
  }
}

@keyframes slclu-born {
  from {
    opacity: 0.22;
    transform: scale(0.96);
  }

  to {
    opacity: 1;
    transform: none;
  }
}

@keyframes slclu-dying {
  to {
    opacity: 0.22;
  }
}

@keyframes slclu-packet-life {
  0% {
    opacity: 0;
  }

  8% {
    opacity: 1;
  }

  76% {
    opacity: 1;
  }

  100% {
    opacity: 0;
  }
}

@media (prefers-reduced-motion: reduce) {
  .slclu-pick,
  .slclu-card,
  .slclu-card__bg,
  .slclu-card__halo,
  .slclu-object,
  .slclu-object rect,
  .slclu-line,
  .slclu-line-label,
  .slclu-flow__step,
  .slclu-flow__mark,
  .slclu-hop__shaft,
  .slclu-step {
    transition: none;
  }

  .slclu-flow__step.is-current .slclu-hop__shaft,
  .slclu-flow__step.is-current .slclu-hop__head,
  .slclu-flow__mark.is-current > *,
  .slclu-card.is-born,
  .slclu-object.is-born,
  .slclu-card.is-dying,
  .slclu-object.is-dying {
    animation: none;
  }

  .slclu-flow__step.is-current .slclu-hop--data .slclu-hop__shaft {
    stroke-dasharray: none;
    stroke-dashoffset: 0;
  }

  .slclu-packet {
    display: none;
  }
}
`;

export function SlimeClusterMapStyles() {
  return <style dangerouslySetInnerHTML={{ __html: SLIME_CLUSTER_MAP_CSS }} />;
}

export default SlimeClusterMapStyles;
