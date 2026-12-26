/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Styles for NemoRLLoop. NemoRLLoop renders this itself, so a page only
 * renders <NemoRLLoop />.
 *
 * Named *Styles.tsx deliberately: check_style_components.py guards CSS
 * template literals by that filename, so a stray backtick or interpolation
 * here fails the hook instead of the docs build.
 *
 * The palette matches the Slime widgets: NVIDIA green for inference (vLLM and
 * Dynamo), amber for training and the RL framework (Megatron Core and NeMo
 * RL), violet for Ray, and gray for inputs. Each nrll-tone--* class sets the
 * three tone variables that the rules below read. Fern sets the dark theme as
 * a .dark class on the root element.
 */
const NEMO_RL_LOOP_CSS = `
.nrll {
  --nrll-text: #1a1a1a;
  --nrll-muted: #5a6572;
  --nrll-faint: #9ca3af;
  --nrll-rule: rgba(0, 0, 0, 0.12);
  --nrll-surface: #ffffff;
  --nrll-panel: #fafafa;
  --nrll-dot: rgba(0, 0, 0, 0.1);
  --nrll-green: #76b900;
  --nrll-green-ink: #3f6600;
  --nrll-green-tint: #f4f9e8;
  --nrll-amber: #d97706;
  --nrll-amber-ink: #92400e;
  --nrll-amber-tint: #fef5e7;
  --nrll-violet: #7c3aed;
  --nrll-violet-ink: #5b21b6;
  --nrll-violet-tint: #f5f3ff;
  --nrll-gray: #9ca3af;
  --nrll-gray-ink: #3f4752;
  --nrll-gray-tint: #f4f5f7;
  --nrll-tip-bg: #1f2328;
  --nrll-tip-text: #f3f4f6;
  container-type: inline-size;
  margin: 1.5rem 0 2rem;
  color: var(--nrll-text);
  font-size: 15px;
  line-height: 1.55;
}

.dark .nrll {
  --nrll-text: #eeeeee;
  --nrll-muted: #a3a9b1;
  --nrll-faint: #6b7280;
  --nrll-rule: rgba(255, 255, 255, 0.14);
  --nrll-surface: #141414;
  --nrll-panel: #0a0a0a;
  --nrll-dot: rgba(255, 255, 255, 0.09);
  --nrll-green: #76b900;
  --nrll-green-ink: #a6dc4f;
  --nrll-green-tint: #121a07;
  --nrll-amber: #f59e0b;
  --nrll-amber-ink: #fbbf24;
  --nrll-amber-tint: #1f1405;
  --nrll-violet: #a78bfa;
  --nrll-violet-ink: #c4b5fd;
  --nrll-violet-tint: #17122b;
  --nrll-gray: #6b7280;
  --nrll-gray-ink: #d1d5db;
  --nrll-gray-tint: #17191c;
  --nrll-tip-bg: #2a2f36;
  --nrll-tip-text: #f3f4f6;
}

.nrll *,
.nrll *::before,
.nrll *::after {
  box-sizing: border-box;
}

.nrll-tone--green {
  --nrll-tone: var(--nrll-green);
  --nrll-tone-ink: var(--nrll-green-ink);
  --nrll-tone-tint: var(--nrll-green-tint);
}

.nrll-tone--amber {
  --nrll-tone: var(--nrll-amber);
  --nrll-tone-ink: var(--nrll-amber-ink);
  --nrll-tone-tint: var(--nrll-amber-tint);
}

.nrll-tone--violet {
  --nrll-tone: var(--nrll-violet);
  --nrll-tone-ink: var(--nrll-violet-ink);
  --nrll-tone-tint: var(--nrll-violet-tint);
}

.nrll-tone--neutral {
  --nrll-tone: var(--nrll-gray);
  --nrll-tone-ink: var(--nrll-gray-ink);
  --nrll-tone-tint: var(--nrll-gray-tint);
}

.nrll-eyebrow {
  margin: 0;
  color: var(--nrll-muted);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.nrll > .nrll-eyebrow {
  margin-bottom: 8px;
}

/* ---- Parts tray ---- */

/* Seven parts: three to a row, or two on a narrower page, with the last row
   centered. */
.nrll-tray {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.nrll-part {
  position: relative;
  display: flex;
  flex: 0 0 calc((100% - 20px) / 3);
  align-items: center;
  gap: 10px;
  min-width: 0;
  min-height: 62px;
  margin: 0;
  padding: 10px 10px 10px 12px;
  border: 1px solid var(--nrll-rule);
  border-radius: 12px;
  background: var(--nrll-surface);
  transition: border-color 0.25s ease, box-shadow 0.25s ease;
}

.nrll-part.is-new {
  border-color: var(--nrll-tone);
  box-shadow: 0 0 0 1px var(--nrll-tone), 0 6px 16px -8px var(--nrll-tone);
}

.nrll-part.is-later {
  border-style: dashed;
}

.nrll-part__icon {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  width: 36px;
  height: 36px;
  border-radius: 9px;
  background: var(--nrll-tone-tint);
  color: var(--nrll-tone-ink);
  transition: background-color 0.25s ease, color 0.25s ease, box-shadow 0.25s ease;
}

.nrll-part.is-later .nrll-part__icon {
  background: transparent;
  color: var(--nrll-faint);
  box-shadow: inset 0 0 0 1px var(--nrll-rule);
}

.nrll-part__icon svg {
  width: 20px;
  height: 20px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.7;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.nrll-part__text {
  display: flex;
  flex: 1;
  flex-direction: column;
  min-width: 0;
}

.nrll-part__name {
  color: var(--nrll-text);
  font-size: 14px;
  font-weight: 700;
  line-height: 1.3;
  white-space: nowrap;
}

.nrll-part__kind {
  color: var(--nrll-muted);
  font-size: 12.5px;
  line-height: 1.35;
}

.nrll-part__info {
  display: inline-flex;
  flex: none;
  align-self: flex-start;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  margin: 0;
  padding: 0;
  border: 1px solid var(--nrll-rule);
  border-radius: 999px;
  background: var(--nrll-surface);
  color: var(--nrll-muted);
  font-family: Georgia, "Times New Roman", serif;
  font-size: 13px;
  font-style: italic;
  font-weight: 700;
  line-height: 1;
  cursor: help;
  transition: border-color 0.2s ease, color 0.2s ease, background-color 0.2s ease;
}

.nrll-part__info:hover,
.nrll-part.is-open .nrll-part__info {
  border-color: var(--nrll-tone);
  background: var(--nrll-tone-tint);
  color: var(--nrll-tone-ink);
}

.nrll-tip {
  position: absolute;
  z-index: 30;
  top: calc(100% + 6px);
  left: 0;
  width: max(100%, 250px);
  padding: 10px 12px;
  border-radius: 10px;
  background: var(--nrll-tip-bg);
  color: var(--nrll-tip-text);
  font-size: 13px;
  font-weight: 400;
  line-height: 1.5;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.22);
  opacity: 0;
  visibility: hidden;
  transform: translateY(-3px);
  transition: opacity 0.15s ease, transform 0.15s ease, visibility 0.15s;
  pointer-events: none;
}

.dark .nrll-tip {
  box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.16), 0 10px 28px rgba(0, 0, 0, 0.5);
}

.nrll-part:nth-child(3n) .nrll-tip {
  right: 0;
  left: auto;
}

.nrll-part__info:hover + .nrll-tip,
.nrll-part__info:focus-visible + .nrll-tip,
.nrll-part.is-open .nrll-tip {
  opacity: 1;
  visibility: visible;
  transform: none;
}

.nrll-caption {
  margin: 10px 0 0;
  color: var(--nrll-muted);
  font-size: 13.5px;
  text-align: center;
}

.nrll-caption__i {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 17px;
  height: 17px;
  margin: 0 1px;
  border: 1px solid var(--nrll-rule);
  border-radius: 999px;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 11px;
  font-style: italic;
  font-weight: 700;
  line-height: 1;
  vertical-align: 1px;
}

/* ---- Stepper ---- */

.nrll-world {
  margin-top: 16px;
  border: 1px solid var(--nrll-rule);
  border-radius: 12px;
  background: var(--nrll-surface);
  overflow: hidden;
}

.nrll-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 16px;
  padding: 14px 16px 10px;
}

.nrll-title {
  margin: 2px 0 0;
  color: var(--nrll-text);
  font-size: 16px;
  font-weight: 700;
}

.nrll-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.nrll-nav,
.nrll-toggle {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin: 0;
  padding: 6px 13px;
  border: 1px solid var(--nrll-rule);
  border-radius: 999px;
  background: var(--nrll-surface);
  color: var(--nrll-text);
  font: inherit;
  font-size: 13.5px;
  font-weight: 600;
  line-height: 1.2;
  cursor: pointer;
  transition: border-color 0.2s ease, background-color 0.2s ease, color 0.2s ease, filter 0.15s ease;
}

.nrll-nav:hover:not(:disabled),
.nrll-toggle:hover {
  border-color: var(--nrll-green);
}

.nrll-nav:disabled {
  color: var(--nrll-faint);
  cursor: default;
}

.nrll-nav--next {
  border-color: var(--nrll-green);
  background: var(--nrll-green);
  color: #000000;
  font-weight: 700;
}

.nrll-nav--next:hover {
  filter: brightness(1.08);
}

.nrll-toggle__box {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 16px;
  height: 16px;
  border: 1.5px solid var(--nrll-faint);
  border-radius: 4px;
  color: #000000;
  font-size: 11px;
  line-height: 1;
}

.nrll-toggle[aria-pressed="true"] {
  border-color: var(--nrll-amber);
  background: var(--nrll-amber-tint);
  color: var(--nrll-amber-ink);
}

.nrll-toggle[aria-pressed="true"] .nrll-toggle__box {
  border-color: var(--nrll-amber);
  background: var(--nrll-amber);
}

.nrll-seg {
  display: inline-flex;
  padding: 2px;
  border: 1px solid var(--nrll-rule);
  border-radius: 999px;
  background: var(--nrll-panel);
}

.nrll-seg button {
  margin: 0;
  padding: 5px 12px;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: var(--nrll-muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.2;
  cursor: pointer;
}

.nrll-seg button[aria-pressed="true"] {
  background: var(--nrll-amber-tint);
  color: var(--nrll-amber-ink);
  box-shadow: inset 0 0 0 1px var(--nrll-amber);
}

.nrll-seg button:last-child[aria-pressed="true"] {
  background: var(--nrll-green-tint);
  color: var(--nrll-green-ink);
  box-shadow: inset 0 0 0 1px var(--nrll-green);
}

.nrll-steps {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 0;
  padding: 0 16px 12px;
  list-style: none;
}

.nrll-steps li {
  margin: 0;
  padding: 0;
}

.nrll-step {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin: 0;
  padding: 4px 11px 4px 5px;
  border: 1px solid var(--nrll-rule);
  border-radius: 999px;
  background: var(--nrll-surface);
  color: var(--nrll-muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.3;
  cursor: pointer;
  transition: border-color 0.2s ease, background-color 0.2s ease, color 0.2s ease;
}

.nrll-step:hover {
  border-color: var(--nrll-green);
  color: var(--nrll-text);
}

.nrll-step__num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  border-radius: 999px;
  background: var(--nrll-panel);
  color: var(--nrll-muted);
  font-size: 11.5px;
  font-weight: 700;
}

.nrll-step.is-done .nrll-step__num {
  background: var(--nrll-green-tint);
  color: var(--nrll-green-ink);
}

.nrll-step[aria-current="step"] {
  border-color: var(--nrll-green);
  background: var(--nrll-green-tint);
  color: var(--nrll-green-ink);
}

.nrll-step[aria-current="step"] .nrll-step__num {
  background: var(--nrll-green);
  color: #000000;
}

.nrll-part__info:focus-visible,
.nrll-nav:focus-visible,
.nrll-toggle:focus-visible,
.nrll-seg button:focus-visible,
.nrll-step:focus-visible {
  outline: 2px solid var(--nrll-green);
  outline-offset: 2px;
}

.nrll-stage {
  border-top: 1px solid var(--nrll-rule);
  border-bottom: 1px solid var(--nrll-rule);
  background-color: var(--nrll-panel);
  background-image: radial-gradient(var(--nrll-dot) 0.9px, transparent 0.9px);
  background-size: 14px 14px;
  overflow-x: auto;
}

.nrll-svg {
  display: block;
  width: 100%;
  min-width: 600px;
  height: auto;
  font-family: inherit;
}

.nrll-status {
  min-height: 132px;
  padding: 12px 16px 14px;
}

.nrll-status p {
  margin: 0;
  color: var(--nrll-text);
  font-size: 14.5px;
}

.nrll-status p + p {
  margin-top: 8px;
}

.nrll-status code {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--nrll-panel);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 0.86em;
}

.nrll-status .nrll-caveat {
  padding: 8px 12px;
  border-left: 3px solid var(--nrll-amber);
  border-radius: 0 8px 8px 0;
  background: var(--nrll-amber-tint);
  font-size: 14px;
}

.nrll-compare {
  width: 100%;
  margin: 12px 0 0;
  border-collapse: collapse;
  font-size: 13.5px;
  line-height: 1.45;
}

.nrll-compare th,
.nrll-compare td {
  padding: 6px 10px;
  border-top: 1px solid var(--nrll-rule);
  text-align: left;
  vertical-align: top;
}

.nrll-compare thead th {
  border-top: 0;
  color: var(--nrll-muted);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.nrll-compare tbody th {
  color: var(--nrll-text);
  font-weight: 600;
}

.nrll-compare td {
  color: var(--nrll-muted);
  transition: background-color 0.25s ease, color 0.25s ease;
}

.nrll-compare td.is-current {
  color: var(--nrll-text);
}

.nrll-compare thead th.is-current:nth-child(2),
.nrll-compare td.is-current:nth-child(2) {
  background: var(--nrll-amber-tint);
}

.nrll-compare thead th.is-current:nth-child(3),
.nrll-compare td.is-current:nth-child(3) {
  background: var(--nrll-green-tint);
}

.nrll-compare thead th.is-current {
  color: var(--nrll-text);
}

.nrll-sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

/* ---- Diagram ---- */

.nrll-zone {
  animation: nrll-in 0.45s ease both;
}

.nrll-zone rect {
  fill: var(--nrll-tone-tint);
  stroke: var(--nrll-tone);
  stroke-width: 1.25;
  transition: x 0.55s ease, y 0.55s ease, width 0.55s ease, height 0.55s ease;
}

.nrll-zone--inner rect {
  fill: none;
  stroke-dasharray: 5 4;
}

.nrll-zone__label {
  fill: var(--nrll-tone-ink);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
}

.nrll-zone__owner {
  fill: var(--nrll-muted);
  font-size: 11.5px;
  font-style: italic;
}

.nrll-node {
  transition: transform 0.55s cubic-bezier(0.2, 0.75, 0.25, 1);
  animation: nrll-in 0.45s ease both;
}

.nrll-node__box {
  fill: var(--nrll-surface);
  stroke: var(--nrll-tone);
  stroke-width: 1.5;
}

.nrll-node.nrll-tone--neutral .nrll-node__box {
  stroke: var(--nrll-faint);
}

.nrll-node__title {
  fill: var(--nrll-text);
  font-size: 14.5px;
  font-weight: 700;
}

.nrll-node__sub {
  fill: var(--nrll-muted);
  font-size: 11.5px;
}

.nrll-weights rect {
  fill: var(--nrll-tone-tint);
  stroke: var(--nrll-tone);
  stroke-width: 1;
}

.nrll-weights text {
  fill: var(--nrll-tone-ink);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10px;
  font-weight: 700;
}

.nrll-chip rect {
  fill: var(--nrll-panel);
  stroke: var(--nrll-faint);
  stroke-width: 1;
}

.nrll-chip text {
  fill: var(--nrll-muted);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.04em;
}

.nrll-chip--gpu rect {
  fill: var(--nrll-tone);
  stroke: var(--nrll-tone);
}

.nrll-chip--gpu text {
  fill: #000000;
}

.nrll-num circle {
  fill: var(--nrll-surface);
  stroke: var(--nrll-tone);
  stroke-width: 1.5;
}

.nrll-num text {
  fill: var(--nrll-tone-ink);
  font-size: 12px;
  font-weight: 700;
}

.nrll-wire {
  animation: nrll-in 0.45s ease both;
}

.nrll-wire path {
  fill: none;
  stroke: var(--nrll-tone);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.nrll-wire polygon {
  fill: var(--nrll-tone);
}

.nrll-wire.nrll-tone--neutral path {
  stroke: var(--nrll-faint);
}

.nrll-wire.nrll-tone--neutral polygon {
  fill: var(--nrll-faint);
}

.nrll-wire--dashed path {
  stroke-dasharray: 6 5;
}

.nrll-wire__label {
  fill: var(--nrll-tone-ink);
  font-family: RobotoMono, ui-monospace, monospace;
  font-size: 11px;
  font-weight: 700;
  paint-order: stroke;
  stroke: var(--nrll-panel);
  stroke-width: 4px;
  stroke-linejoin: round;
  animation: nrll-in 0.45s ease both;
}

.nrll-wire__label--on-violet {
  stroke: var(--nrll-violet-tint);
}

.nrll-wire__label--on-green {
  stroke: var(--nrll-green-tint);
}

.nrll-center {
  fill: var(--nrll-muted);
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.04em;
}

@keyframes nrll-in {
  from {
    opacity: 0;
  }
  to {
    opacity: 1;
  }
}

@container (max-width: 759px) {
  .nrll-part {
    flex-basis: calc((100% - 10px) / 2);
  }

  .nrll-part:nth-child(3n) .nrll-tip {
    right: auto;
    left: 0;
  }

  .nrll-part:nth-child(2n) .nrll-tip {
    right: 0;
    left: auto;
  }
}

@media (max-width: 759px) {
  .nrll-part {
    flex-basis: calc((100% - 10px) / 2);
  }

  .nrll-part:nth-child(3n) .nrll-tip {
    right: auto;
    left: 0;
  }

  .nrll-part:nth-child(2n) .nrll-tip {
    right: 0;
    left: auto;
  }
}

@container (max-width: 480px) {
  .nrll-part__icon {
    display: none;
  }

  .nrll-part__name {
    white-space: normal;
  }
}

@media (max-width: 480px) {
  .nrll-part__icon {
    display: none;
  }

  .nrll-part__name {
    white-space: normal;
  }
}

/* A phone can't fit the table's three columns, so each row stacks: the part,
   then each column's value under its own label. */
@container (max-width: 520px) {
  .nrll-compare thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }

  .nrll-compare tbody,
  .nrll-compare tr,
  .nrll-compare tbody th,
  .nrll-compare td {
    display: block;
  }

  .nrll-compare tr {
    padding: 8px 0 10px;
    border-top: 1px solid var(--nrll-rule);
  }

  .nrll-compare tbody th,
  .nrll-compare td {
    padding: 3px 8px;
    border-top: 0;
  }

  .nrll-compare td {
    margin-top: 4px;
    border-radius: 6px;
  }

  .nrll-compare td::before {
    content: attr(data-label);
    display: block;
    color: var(--nrll-muted);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
}

@media (max-width: 520px) {
  .nrll-compare thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip: rect(0 0 0 0);
  }

  .nrll-compare tbody,
  .nrll-compare tr,
  .nrll-compare tbody th,
  .nrll-compare td {
    display: block;
  }

  .nrll-compare tr {
    padding: 8px 0 10px;
    border-top: 1px solid var(--nrll-rule);
  }

  .nrll-compare tbody th,
  .nrll-compare td {
    padding: 3px 8px;
    border-top: 0;
  }

  .nrll-compare td {
    margin-top: 4px;
    border-radius: 6px;
  }

  .nrll-compare td::before {
    content: attr(data-label);
    display: block;
    color: var(--nrll-muted);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
}

@media (prefers-reduced-motion: reduce) {
  .nrll-part,
  .nrll-part__icon,
  .nrll-tip,
  .nrll-node,
  .nrll-zone rect,
  .nrll-compare td {
    transition: none;
  }

  .nrll-node,
  .nrll-zone,
  .nrll-wire,
  .nrll-wire__label {
    animation: none;
  }
}
`;

export function NemoRLLoopStyles() {
  return <style dangerouslySetInnerHTML={{ __html: NEMO_RL_LOOP_CSS }} />;
}

export default NemoRLLoopStyles;
