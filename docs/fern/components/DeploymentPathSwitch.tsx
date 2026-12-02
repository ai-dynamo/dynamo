/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * DeploymentPathSwitch: the Kubernetes/Local toggle shown at the top of the
 * Deployment entry pages. It matches the sidebar toggle that custom.js adds
 * (styles in main.css, .dyn-path-toggle), so readers who land from search see
 * which path they are on and can switch. Plain links, no client JavaScript.
 *
 * Usage (hrefs are relative to the page, so they work for every version and
 * locale):
 *
 *     <DeploymentPathSwitch current="kubernetes" kubernetes="quickstart" local="../../cli/getting-started/quickstart" />
 */

type Path = "kubernetes" | "local";

const PATHS: { key: Path; label: string; note: string }[] = [
  { key: "kubernetes", label: "Kubernetes", note: "Recommended" },
  { key: "local", label: "Local", note: "One machine" },
];

export function DeploymentPathSwitch(props: { current: Path; kubernetes: string; local: string }) {
  return (
    <div className="dyn-path-toggle dyn-path-toggle--page" role="group" aria-label="Deployment path">
      {PATHS.map((p) => {
        const on = p.key === props.current;
        return (
          <a
            key={p.key}
            href={props[p.key]}
            className={on ? "dyn-active" : undefined}
            aria-current={on ? "true" : undefined}
          >
            <span className="dyn-path-toggle-label">{p.label}</span>
            <span className="dyn-path-toggle-note">{p.note}</span>
          </a>
        );
      })}
    </div>
  );
}
