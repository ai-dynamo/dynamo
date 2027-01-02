/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Styles for NemoRLRound. NemoRLRound renders this itself, so a page only
 * renders <NemoRLRound />.
 *
 * Named *Styles.tsx deliberately: check_style_components.py guards CSS
 * template literals by that filename, so a stray backtick or interpolation
 * here fails the hook instead of the docs build.
 *
 * The palette matches the Slime overview widgets: NVIDIA green for Dynamo
 * and inference (the frontend, NATS, etcd, and the vLLM engines), amber for
 * NeMo RL's loop and training (the SingleController, the math environment,
 * and Megatron Core), and violet for Ray, because a gray Ray cluster reads as
 * background. Hovering an owner card rings that owner's parts in its color:
 * the nrrd--focus classes on the root pick the ring color. Fern sets the dark
 * theme as a .dark class on the root element.
 */
const NEMO_RL_ROUND_CSS = `
.nrrd {
  --nrrd-text: #1a1a1a;
  --nrrd-muted: #5a6572;
  --nrrd-faint: #9ca3af;
  --nrrd-rule: rgba(0, 0, 0, 0.12);
  --nrrd-surface: #ffffff;
  --nrrd-panel: #fafafa;
  --nrrd-dot: rgba(0, 0, 0, 0.1);
  --nrrd-wire: #c4c9d0;
  --nrrd-green: #76b900;
  --nrrd-green-ink: #3f6600;
  --nrrd-green-tint: #f4f9e8;
  --nrrd-amber: #d97706;
  --nrrd-amber-ink: #92400e;
  --nrrd-amber-tint: #fef5e7;
  --nrrd-violet: #7c3aed;
  --nrrd-violet-ink: #5b21b6;
  --nrrd-violet-tint: #f5f3ff;
  --nrrd-spark-rest: 0.28;
  --nrrd-spark-past: 0.6;
  container-type: inline-size;
  margin: 1.5rem 0 2rem;
  color: var(--nrrd-text);
  font-size: 15px;
  line-height: 1.55;
}

.dark .nrrd {
  --nrrd-text: #eeeeee;
  --nrrd-muted: #a3a9b1;
  --nrrd-faint: #6b7280;
  --nrrd-rule: rgba(255, 255, 255, 0.14);
  --nrrd-surface: #141414;
  --nrrd-panel: #0a0a0a;
  --nrrd-dot: rgba(255, 255, 255, 0.09);
  --nrrd-wire: #3f4650;
  --nrrd-green: #76b900;
  --nrrd-green-ink: #a6dc4f;
  --nrrd-green-tint: #121a07;
  --nrrd-amber: #f59e0b;
  --nrrd-amber-ink: #fbbf24;
  --nrrd-amber-tint: #1f1405;
  --nrrd-violet: #a78bfa;
  --nrrd-violet-ink: #c4b5fd;
  --nrrd-violet-tint: #17122b;
  --nrrd-spark-rest: 0.42;
  --nrrd-spark-past: 0.74;
}

.nrrd *,
.nrrd *::before,
.nrrd *::after {
  box-sizing: border-box;
}

/* ---- Owner cards ---- */

.nrrd-owners {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 0;
  padding: 0;
}

.nrrd-owner {
  display: flex;
  flex-direction: column;
  margin: 0;
  padding: 16px 16px 14px;
  border: 1px solid var(--nrrd-rule);
  border-top: 3px solid var(--nrrd-owner);
  border-radius: 12px;
  background: var(--nrrd-surface);
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.nrrd-owner:hover {
  border-color: var(--nrrd-owner);
  box-shadow: 0 0 0 1px var(--nrrd-owner);
}

.nrrd-owner--dynamo {
  --nrrd-owner: var(--nrrd-green);
  --nrrd-owner-ink: var(--nrrd-green-ink);
  --nrrd-owner-tint: var(--nrrd-green-tint);
}

.nrrd-owner--nemorl {
  --nrrd-owner: var(--nrrd-amber);
  --nrrd-owner-ink: var(--nrrd-amber-ink);
  --nrrd-owner-tint: var(--nrrd-amber-tint);
}

.nrrd-owner--ray {
  --nrrd-owner: var(--nrrd-violet);
  --nrrd-owner-ink: var(--nrrd-violet-ink);
  --nrrd-owner-tint: var(--nrrd-violet-tint);
}

.nrrd-owner__eyebrow {
  margin: 0;
  color: var(--nrrd-muted);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.nrrd-owner__num {
  margin-right: 6px;
  color: var(--nrrd-owner-ink);
}

.nrrd-owner__name {
  margin: 6px 0;
  color: var(--nrrd-text);
  font-size: 19px;
  font-weight: 700;
  line-height: 1.25;
}

.nrrd-owner__text {
  flex: 1;
  margin: 0;
  color: var(--nrrd-text);
  font-size: 14px;
  line-height: 1.55;
}

.nrrd-flow {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
  margin-top: 14px;
}

.nrrd-flow span {
  padding: 3px 8px;
  border: 1px solid var(--nrrd-owner);
  border-radius: 999px;
  background: var(--nrrd-owner-tint);
  color: var(--nrrd-owner-ink);
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}

.nrrd-flow b {
  color: var(--nrrd-owner);
  font-size: 15px;
  line-height: 1;
}

.nrrd-caption {
  margin: 12px 0 0;
  color: var(--nrrd-muted);
  font-size: 14px;
  text-align: center;
}

/* ---- One training step ---- */

.nrrd-world {
  margin-top: 16px;
  border: 1px solid var(--nrrd-rule);
  border-radius: 12px;
  background: var(--nrrd-surface);
  overflow: hidden;
}

.nrrd-world__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 18px;
  padding: 14px 16px 10px;
}

.nrrd-count {
  flex: 1 1 200px;
  min-width: 0;
}

.nrrd-eyebrow {
  margin: 0;
  color: var(--nrrd-muted);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.nrrd-count__value {
  margin: 2px 0 0;
  color: var(--nrrd-text);
  font-size: 17px;
  font-weight: 700;
  line-height: 1.35;
}

.nrrd-count__reward {
  color: var(--nrrd-muted);
  font-size: 14px;
  font-weight: 600;
  white-space: nowrap;
}

.nrrd-count__reward::before {
  content: "·";
  margin: 0 8px;
  color: var(--nrrd-faint);
}

.nrrd-count__note {
  flex: 1 1 100%;
  margin: 0;
  color: var(--nrrd-muted);
  font-size: 13px;
  line-height: 1.5;
}

.nrrd-spark {
  display: flex;
  flex: none;
  flex-direction: column;
  align-items: flex-start;
  gap: 3px;
}

.nrrd-spark__chart {
  display: block;
  width: 175px;
  height: 32px;
  overflow: visible;
}

.nrrd-spark__label {
  color: var(--nrrd-muted);
  font-size: 11.5px;
  line-height: 1.2;
}

.nrrd-spark__base {
  stroke: var(--nrrd-rule);
  stroke-width: 1;
}

.nrrd-spark__hit {
  fill: transparent;
}

.nrrd-spark__fill {
  fill: var(--nrrd-amber);
  opacity: var(--nrrd-spark-rest);
  transition: opacity 0.2s ease;
}

.nrrd-spark__bar.is-past .nrrd-spark__fill {
  opacity: var(--nrrd-spark-past);
}

.nrrd-spark__bar.is-current .nrrd-spark__fill {
  opacity: 1;
}

.nrrd-spark__bar:hover .nrrd-spark__fill {
  opacity: 0.85;
}

.nrrd-play {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  padding: 7px 16px;
  border: 1px solid var(--nrrd-green);
  border-radius: 999px;
  background: var(--nrrd-green);
  color: #000000;
  font: inherit;
  font-size: 14px;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
  cursor: pointer;
  transition: filter 0.15s ease;
}

.nrrd-play:hover {
  filter: brightness(1.08);
}

.nrrd-play__icon {
  display: inline-block;
  width: 1em;
  text-align: center;
}

.nrrd-stages {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 0;
  padding: 0 16px 12px;
  list-style: none;
}

.nrrd-stages li {
  margin: 0;
  padding: 0;
}

.nrrd-stage-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  padding: 4px 11px 4px 5px;
  border: 1px solid var(--nrrd-rule);
  border-radius: 999px;
  background: var(--nrrd-surface);
  color: var(--nrrd-muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.3;
  cursor: pointer;
  transition: border-color 0.2s ease, background-color 0.2s ease, color 0.2s ease;
}

.nrrd-stage-btn:hover {
  border-color: var(--nrrd-green);
  color: var(--nrrd-text);
}

.nrrd-stage-btn__num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  border-radius: 999px;
  background: var(--nrrd-panel);
  color: var(--nrrd-muted);
  font-size: 11.5px;
  font-weight: 700;
}

.nrrd-stage-btn.is-done .nrrd-stage-btn__num {
  background: var(--nrrd-green-tint);
  color: var(--nrrd-green-ink);
}

.nrrd-stage-btn[aria-current="step"] {
  border-color: var(--nrrd-green);
  background: var(--nrrd-green-tint);
  color: var(--nrrd-green-ink);
}

.nrrd-stage-btn[aria-current="step"] .nrrd-stage-btn__num {
  background: var(--nrrd-green);
  color: #000000;
}

.nrrd-play:focus-visible,
.nrrd-stage-btn:focus-visible {
  outline: 2px solid var(--nrrd-green);
  outline-offset: 2px;
}

.nrrd-canvas {
  border-top: 1px solid var(--nrrd-rule);
  border-bottom: 1px solid var(--nrrd-rule);
  background-color: var(--nrrd-panel);
  background-image: radial-gradient(var(--nrrd-dot) 0.9px, transparent 0.9px);
  background-size: 14px 14px;
  overflow-x: auto;
}

.nrrd-svg {
  display: block;
  width: 100%;
  min-width: 600px;
  height: auto;
  font-family: inherit;
}

.nrrd-status {
  min-height: 148px;
  padding: 12px 16px 4px;
}

.nrrd-status__title {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
  margin: 0;
  color: var(--nrrd-text);
  font-size: 15px;
  font-weight: 700;
}

.nrrd-status__text {
  margin: 4px 0 0;
  color: var(--nrrd-text);
  font-size: 14.5px;
}

.nrrd-status code {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--nrrd-panel);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 0.86em;
}

.nrrd-tag {
  padding: 1px 8px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.02em;
}

.nrrd-tag--dynamo {
  background: var(--nrrd-green-tint);
  color: var(--nrrd-green-ink);
  box-shadow: inset 0 0 0 1px var(--nrrd-green);
}

.nrrd-tag--nemorl {
  background: var(--nrrd-amber-tint);
  color: var(--nrrd-amber-ink);
  box-shadow: inset 0 0 0 1px var(--nrrd-amber);
}

.nrrd-tag--ray {
  background: var(--nrrd-violet-tint);
  color: var(--nrrd-violet-ink);
  box-shadow: inset 0 0 0 1px var(--nrrd-violet);
}

.nrrd-footnote {
  margin: 0;
  padding: 0 16px 14px;
  color: var(--nrrd-muted);
  font-size: 12.5px;
}

/* ---- Diagram ---- */

.nrrd-zone {
  fill: var(--nrrd-violet-tint);
  stroke: var(--nrrd-violet);
  stroke-width: 1.25;
  transition: stroke-width 0.25s ease;
}

.nrrd-zone.is-focus {
  stroke-width: 2.75;
}

.nrrd-zone-label {
  fill: var(--nrrd-violet-ink);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
}

.nrrd-zone-note {
  fill: var(--nrrd-muted);
  font-size: 11.5px;
  font-style: italic;
}

.nrrd-node {
  transition: opacity 0.3s ease, transform 0.3s ease;
}

.nrrd-node.is-active {
  transform: translateY(-2px);
}

.nrrd-node.is-dim {
  opacity: 0.38;
}

.nrrd-node__box {
  fill: var(--nrrd-surface);
  stroke-width: 1.5;
  transition: stroke-width 0.25s ease, stroke 0.25s ease;
}

.nrrd-node__halo {
  fill: none;
  stroke-width: 8;
  opacity: 0;
  transition: opacity 0.3s ease;
}

.nrrd-node.nrrd-tone--amber .nrrd-node__box,
.nrrd-node.nrrd-tone--amber .nrrd-node__halo {
  stroke: var(--nrrd-amber);
}

.nrrd-node.nrrd-tone--green .nrrd-node__box,
.nrrd-node.nrrd-tone--green .nrrd-node__halo {
  stroke: var(--nrrd-green);
}

.nrrd-node.is-active .nrrd-node__box,
.nrrd-node.is-focus .nrrd-node__box {
  stroke-width: 2.25;
}

.nrrd-node.is-active .nrrd-node__halo,
.nrrd-node.is-focus .nrrd-node__halo {
  opacity: 0.2;
}

.nrrd--focus-dynamo .nrrd-node.is-focus .nrrd-node__halo {
  stroke: var(--nrrd-green);
}

.nrrd--focus-nemorl .nrrd-node.is-focus .nrrd-node__halo {
  stroke: var(--nrrd-amber);
  opacity: 0.3;
}

.nrrd--focus-ray .nrrd-node.is-focus .nrrd-node__box,
.nrrd--focus-ray .nrrd-node.is-focus .nrrd-node__halo {
  stroke: var(--nrrd-violet);
}

.nrrd-node__title {
  fill: var(--nrrd-text);
  font-size: 14.5px;
  font-weight: 700;
}

.nrrd-node__sub {
  fill: var(--nrrd-muted);
  font-size: 11.5px;
}

.nrrd-hw rect {
  fill: var(--nrrd-panel);
  stroke: var(--nrrd-faint);
  stroke-width: 1;
}

.nrrd-hw text {
  fill: var(--nrrd-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.04em;
}

.nrrd-tone--amber .nrrd-hw--gpu rect {
  fill: var(--nrrd-amber);
  stroke: var(--nrrd-amber);
}

.nrrd-tone--green .nrrd-hw--gpu rect {
  fill: var(--nrrd-green);
  stroke: var(--nrrd-green);
}

.nrrd-hw--gpu text {
  fill: #000000;
}

.nrrd-wire {
  fill: none;
  stroke: var(--nrrd-wire);
  stroke-width: 1.75;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: stroke 0.3s ease, opacity 0.3s ease;
}

.nrrd-wire--dashed {
  stroke-dasharray: 6 5;
}

.nrrd-head {
  fill: var(--nrrd-wire);
  transition: fill 0.3s ease, opacity 0.3s ease;
}

.nrrd-wire.is-active.nrrd-tone--green {
  stroke: var(--nrrd-green);
  stroke-width: 2.25;
}

.nrrd-wire.is-active.nrrd-tone--amber {
  stroke: var(--nrrd-amber);
  stroke-width: 2.25;
}

.nrrd-head.is-active.nrrd-tone--green {
  fill: var(--nrrd-green);
}

.nrrd-head.is-active.nrrd-tone--amber {
  fill: var(--nrrd-amber);
}

.nrrd-wire.is-quiet,
.nrrd-head.is-quiet {
  opacity: 0.45;
}

.nrrd-wire-label {
  fill: var(--nrrd-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 11px;
  paint-order: stroke;
  stroke: var(--nrrd-violet-tint);
  stroke-width: 4px;
  stroke-linejoin: round;
  transition: fill 0.3s ease, opacity 0.3s ease;
}

.nrrd-wire-label.is-active.nrrd-tone--green {
  fill: var(--nrrd-green-ink);
  font-weight: 700;
}

.nrrd-wire-label.is-active.nrrd-tone--amber {
  fill: var(--nrrd-amber-ink);
  font-weight: 700;
}

.nrrd-wire-label.is-quiet {
  opacity: 0.55;
}

/* Packets fade in when their trip starts; a one-time packet fades out after it arrives. */

.nrrd-packet {
  animation: nrrd-packet-in 0.15s linear both;
}

.nrrd-packet.is-once {
  animation-name: nrrd-packet-once;
  animation-timing-function: linear;
}

.nrrd-packet circle {
  stroke: var(--nrrd-surface);
  stroke-width: 1.5;
}

.nrrd-packet--request circle {
  fill: var(--nrrd-green);
}

.nrrd-packet--return circle {
  fill: var(--nrrd-green);
  fill-opacity: 0.5;
}

.nrrd-packet--event circle {
  fill: var(--nrrd-surface);
  stroke: var(--nrrd-green);
  stroke-width: 2;
}

.nrrd-packet--amber circle,
.nrrd-packet--reward circle {
  fill: var(--nrrd-amber);
}

.nrrd-packet--weights rect {
  fill: var(--nrrd-amber);
  stroke: var(--nrrd-surface);
  stroke-width: 1.5;
}

.nrrd-packet--weights text {
  fill: #000000;
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10.5px;
  font-weight: 700;
}

.nrrd-dot {
  transform-box: fill-box;
  transform-origin: center;
}

.nrrd-dot.is-new {
  animation: nrrd-pop 0.35s ease-out both;
}

.nrrd-dot--hit {
  fill: var(--nrrd-amber);
}

.nrrd-dot--miss {
  fill: var(--nrrd-surface);
  stroke: var(--nrrd-faint);
  stroke-width: 1.5;
}

.nrrd-progress__track {
  fill: var(--nrrd-amber-tint);
  stroke: var(--nrrd-amber);
  stroke-width: 0.75;
  stroke-opacity: 0.5;
}

.nrrd-progress__bar {
  fill: var(--nrrd-amber);
  transform-box: fill-box;
  transform-origin: left center;
  animation: nrrd-grow 3s linear both;
}

.nrrd-progress__label {
  fill: var(--nrrd-amber-ink);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10px;
}

.nrrd-version rect {
  fill: var(--nrrd-green-tint);
  stroke: var(--nrrd-green);
  stroke-width: 1;
}

.nrrd-version text {
  fill: var(--nrrd-green-ink);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10.5px;
  font-weight: 700;
}

.nrrd-version.is-loading rect {
  animation: nrrd-pulse 1s ease-in-out infinite;
}

/* The weight sync swaps each engine's line and chip when its new weights arrive. */

.nrrd-swap-out {
  animation: nrrd-swap-out 0.3s ease both;
}

.nrrd-swap-in {
  animation: nrrd-swap-in 0.3s ease both;
}

.nrrd-cache__label {
  fill: var(--nrrd-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10px;
}

.nrrd-cell {
  fill: var(--nrrd-surface);
  stroke: var(--nrrd-faint);
  stroke-width: 1;
}

.nrrd-cell-fill {
  fill: var(--nrrd-green);
  fill-opacity: 0.45;
  stroke: var(--nrrd-green);
  stroke-width: 1;
  transform-box: fill-box;
  transform-origin: center;
}

.nrrd-cell-fill.is-shared {
  fill-opacity: 1;
}

.nrrd-cell-fill.is-filling {
  animation: nrrd-pop 0.35s ease-out both;
}

.nrrd-cell-fill.is-flushing {
  animation: nrrd-flush 0.45s ease-in both;
}

@keyframes nrrd-pop {
  from {
    opacity: 0;
    transform: scale(0.3);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

@keyframes nrrd-flush {
  from {
    opacity: 1;
    transform: scale(1);
  }
  to {
    opacity: 0;
    transform: scale(0.3);
  }
}

@keyframes nrrd-grow {
  from {
    transform: scaleX(0);
  }
  to {
    transform: scaleX(1);
  }
}

@keyframes nrrd-pulse {
  50% {
    fill: var(--nrrd-surface);
  }
}

@keyframes nrrd-swap-out {
  from {
    opacity: 1;
  }
  to {
    opacity: 0;
  }
}

@keyframes nrrd-swap-in {
  from {
    opacity: 0;
  }
  to {
    opacity: 1;
  }
}

@keyframes nrrd-packet-in {
  from {
    opacity: 0;
  }
  to {
    opacity: 1;
  }
}

@keyframes nrrd-packet-once {
  0% {
    opacity: 0;
  }
  6% {
    opacity: 1;
  }
  82% {
    opacity: 1;
  }
  100% {
    opacity: 0;
  }
}

@container (max-width: 640px) {
  .nrrd-owners {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media (max-width: 640px) {
  .nrrd-owners {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media (prefers-reduced-motion: reduce) {
  .nrrd-packet {
    display: none;
  }

  .nrrd-owner,
  .nrrd-node,
  .nrrd-node__box,
  .nrrd-node__halo,
  .nrrd-zone,
  .nrrd-wire,
  .nrrd-head,
  .nrrd-wire-label,
  .nrrd-spark__fill,
  .nrrd-stage-btn,
  .nrrd-play {
    transition: none;
  }

  .nrrd-node.is-active {
    transform: none;
  }

  .nrrd-swap-out {
    display: none;
  }

  .nrrd-swap-in,
  .nrrd-dot.is-new,
  .nrrd-progress__bar,
  .nrrd-version.is-loading rect,
  .nrrd-cell-fill.is-filling,
  .nrrd-cell-fill.is-flushing {
    animation: none;
  }
}
`;

export function NemoRLRoundStyles() {
  return <style dangerouslySetInnerHTML={{ __html: NEMO_RL_ROUND_CSS }} />;
}

export default NemoRLRoundStyles;
