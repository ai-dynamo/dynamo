/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Styles for SlimeRoutingChart. SlimeRoutingChart renders this itself, so a
 * page only renders <SlimeRoutingChart />.
 *
 * Named *Styles.tsx deliberately: check_style_components.py guards CSS
 * template literals by that filename, so a stray backtick or interpolation
 * here fails the hook instead of the docs build.
 *
 * Two series: KV-aware routing in blue and round-robin in orange, the first
 * two slots of a categorical palette validated for color-vision deficiency
 * against the site's white and black backgrounds. Text never takes a series
 * color; the swatch or key beside it carries the identity. Fern sets the dark
 * theme as a .dark class on the root element.
 */
const SLIME_ROUTING_CHART_CSS = `
.slrc {
  --slrc-text: #1a1a1a;
  --slrc-muted: #5a6572;
  --slrc-faint: #8a929c;
  --slrc-grid: #e6e7ea;
  --slrc-axis: #c4c8ce;
  --slrc-band: rgba(0, 0, 0, 0.045);
  --slrc-panel: #fafafa;
  --slrc-rule: rgba(0, 0, 0, 0.1);
  --slrc-kv: #2a78d6;
  --slrc-rr: #eb6834;
  --slrc-tip-bg: #1f2328;
  --slrc-tip-text: #f3f4f6;
  --slrc-tip-muted: #b6bcc4;
  container-type: inline-size;
  margin: 1.5rem 0 2rem;
  color: var(--slrc-text);
  font-size: 14px;
  line-height: 1.5;
}

.dark .slrc {
  --slrc-text: #eeeeee;
  --slrc-muted: #a3a9b1;
  --slrc-faint: #7b828c;
  --slrc-grid: #24262a;
  --slrc-axis: #3a3d43;
  --slrc-band: rgba(255, 255, 255, 0.06);
  --slrc-panel: #0a0a0a;
  --slrc-rule: rgba(255, 255, 255, 0.12);
  --slrc-kv: #3987e5;
  --slrc-rr: #d95926;
}

.slrc-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 20px;
  margin: 0 0 12px;
  color: var(--slrc-muted);
}

.slrc-key {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.slrc-swatch {
  width: 12px;
  height: 12px;
  border-radius: 3px;
  background: var(--slrc-key-color);
}

.slrc-key--kv,
.slrc-tip__row--kv {
  --slrc-key-color: var(--slrc-kv);
}

.slrc-key--rr,
.slrc-tip__row--rr {
  --slrc-key-color: var(--slrc-rr);
}

.slrc-panels {
  display: grid;
  gap: 16px;
}

@container (min-width: 720px) {
  .slrc-panels {
    grid-template-columns: 1fr 1fr;
  }
}

.slrc-panel {
  margin: 0;
  padding: 14px 16px 12px;
  border: 1px solid var(--slrc-rule);
  border-radius: 10px;
  background: var(--slrc-panel);
}

.slrc-panel__title {
  margin: 0;
  font-weight: 600;
  color: var(--slrc-text);
}

.slrc-panel__unit {
  margin: 0 0 10px;
  font-size: 13px;
  color: var(--slrc-muted);
}

.slrc-plot {
  display: grid;
  grid-template-columns: 40px 1fr;
  grid-template-rows: 150px auto;
}

.slrc-yaxis {
  position: relative;
}

.slrc-yaxis__tick {
  position: absolute;
  right: 8px;
  transform: translateY(50%);
  font-size: 12px;
  line-height: 1;
  color: var(--slrc-faint);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.slrc-area {
  position: relative;
  border-bottom: 1px solid var(--slrc-axis);
}

.slrc-gridline {
  position: absolute;
  left: 0;
  right: 0;
  height: 0;
  border-top: 1px solid var(--slrc-grid);
}

.slrc-groups {
  position: absolute;
  inset: 0;
  display: flex;
}

.slrc-group {
  position: relative;
  flex: 1 1 0;
  min-width: 0;
  display: flex;
  align-items: flex-end;
  justify-content: center;
  gap: 2px;
  border-radius: 4px 4px 0 0;
  outline: none;
  cursor: default;
}

.slrc-group:hover,
.slrc-group:focus-visible,
.slrc-group--active {
  background: var(--slrc-band);
}

.slrc-group:focus-visible {
  box-shadow: inset 0 0 0 2px var(--slrc-muted);
}

.slrc-bar {
  flex: 0 1 20px;
  max-width: 34%;
  min-height: 1px;
  border-radius: 4px 4px 0 0;
  background: var(--slrc-key-color);
}

.slrc-bar--kv {
  --slrc-key-color: var(--slrc-kv);
}

.slrc-bar--rr {
  --slrc-key-color: var(--slrc-rr);
}

.slrc-xaxis {
  grid-column: 2;
  display: flex;
  padding-top: 6px;
}

.slrc-xaxis__tick {
  flex: 1 1 0;
  text-align: center;
  font-size: 12px;
  line-height: 1;
  color: var(--slrc-faint);
  font-variant-numeric: tabular-nums;
}

.slrc-xaxis__title {
  grid-column: 2;
  margin-top: 6px;
  text-align: center;
  font-size: 12px;
  color: var(--slrc-faint);
}

.slrc-panel__note {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--slrc-muted);
}

.slrc-tip {
  display: block;
  position: absolute;
  z-index: 2;
  bottom: calc(100% + 8px);
  min-width: 132px;
  padding: 8px 10px;
  border-radius: 6px;
  background: var(--slrc-tip-bg);
  color: var(--slrc-tip-text);
  font-size: 13px;
  line-height: 1.4;
  pointer-events: none;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
}

.dark .slrc-tip {
  box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.16), 0 10px 28px rgba(0, 0, 0, 0.5);
}

.slrc-tip--middle {
  left: 50%;
  transform: translateX(-50%);
}

.slrc-tip--start {
  left: 0;
}

.slrc-tip--end {
  right: 0;
}

.slrc-tip__title {
  display: block;
  margin: 0 0 4px;
  color: var(--slrc-tip-muted);
}

.slrc-tip__row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0;
  white-space: nowrap;
}

.slrc-tip__key {
  width: 12px;
  height: 0;
  border-top: 2px solid var(--slrc-key-color);
  border-radius: 1px;
}

.slrc-tip__value {
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.slrc-tip__label {
  color: var(--slrc-tip-muted);
}

.slrc-table {
  margin-top: 12px;
  color: var(--slrc-muted);
}

.slrc-table summary {
  cursor: pointer;
  width: fit-content;
}

.slrc-table__scroll {
  overflow-x: auto;
}

.slrc-table table {
  margin-top: 8px;
  border-collapse: collapse;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}

.slrc-table th,
.slrc-table td {
  padding: 4px 12px;
  border-bottom: 1px solid var(--slrc-rule);
  text-align: right;
  white-space: nowrap;
}

.slrc-table th:first-child,
.slrc-table td:first-child {
  text-align: left;
}

.slrc-table th[scope="colgroup"] {
  text-align: center;
}

.slrc-table thead tr:first-child th,
.slrc-table thead tr:first-child td {
  border-bottom: none;
  padding-bottom: 0;
}

.slrc-table th {
  font-weight: 600;
  color: var(--slrc-text);
}

.slrc-table tfoot td {
  border-bottom: none;
  font-weight: 600;
  color: var(--slrc-text);
}

@container (max-width: 480px) {
  .slrc-table th,
  .slrc-table td {
    padding: 4px 6px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .slrc-group {
    transition: none;
  }
}
`;

export function SlimeRoutingChartStyles() {
  return <style dangerouslySetInnerHTML={{ __html: SLIME_ROUTING_CHART_CSS }} />;
}

export default SlimeRoutingChartStyles;
