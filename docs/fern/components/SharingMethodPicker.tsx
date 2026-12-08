/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A figure whose panels act as tabs. Clicking a panel of the figure shows the
 * matching explanation underneath it.
 *
 * The page supplies everything a reader sees as MDX children: an <img> (so
 * Fern rewrites its relative path), then one SharingMethod per panel, holding
 * Markdown. The component only lays them out and tracks the selection, so the
 * text stays in the page source. Usage is in components/README.md.
 *
 * Props:
 *   size     the figure's viewBox width and height, [w, h]
 *   regions  one [x, y, w, h] per SharingMethod, in viewBox units, in order
 *   initial  index of the method selected on load (default 0)
 *   hint     a short line under the figure telling the reader to click
 */
"use client";

import { Children, isValidElement, useRef, useState } from "react";
import type { KeyboardEvent, ReactElement, ReactNode } from "react";

import { SHARING_PICKER_CSS } from "./SharingMethodPickerStyles";

type Region = [number, number, number, number];

type MethodProps = { title: string; children?: ReactNode };

export function SharingMethod({ children }: MethodProps) {
  return <>{children}</>;
}

// Fern wraps each JSX child of a custom component in its own ErrorBoundary, so
// look through single-child wrappers for the SharingMethod inside.
function findMethod(node: ReactNode, depth = 0): ReactElement<MethodProps> | null {
  if (!isValidElement(node) || depth > 3) return null;
  const props = node.props as MethodProps;
  if (typeof props.title === "string") return node as ReactElement<MethodProps>;
  return isValidElement(props.children) ? findMethod(props.children, depth + 1) : null;
}

export function SharingMethodPicker({
  size,
  regions,
  initial = 0,
  hint,
  children,
}: {
  size: [number, number];
  regions: Region[];
  initial?: number;
  hint?: string;
  children?: ReactNode;
}) {
  const nodes = Children.toArray(children);
  const methods = nodes.map((node) => findMethod(node)).filter((m): m is ReactElement<MethodProps> => m !== null);
  const figure = nodes.filter((node) => findMethod(node) === null);
  const [selected, setSelected] = useState(Math.min(Math.max(initial, 0), methods.length - 1));
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  const [w, h] = size;

  function onKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const last = methods.length - 1;
    const moves: Record<string, number> = {
      ArrowRight: index === last ? 0 : index + 1,
      ArrowLeft: index === 0 ? last : index - 1,
      Home: 0,
      End: last,
    };
    if (!(event.key in moves)) return;
    event.preventDefault();
    setSelected(moves[event.key]);
    buttons.current[moves[event.key]]?.focus();
  }

  return (
    <>
      <style>{SHARING_PICKER_CSS}</style>
      <div className="smp">
        <div className="smp-figure" role="tablist" aria-label="Ways to share a GPU">
          {figure}
          {methods.map((method, index) => {
            const [x, y, rw, rh] = regions[index] ?? [0, 0, 0, 0];
            return (
              <button
                key={method.props.title}
                ref={(el) => {
                  buttons.current[index] = el;
                }}
                type="button"
                role="tab"
                className="smp-hit"
                id={`smp-tab-${index}`}
                aria-label={method.props.title}
                aria-selected={selected === index}
                aria-controls={`smp-panel-${index}`}
                tabIndex={selected === index ? 0 : -1}
                style={{
                  left: `${(x / w) * 100}%`,
                  top: `${(y / h) * 100}%`,
                  width: `${(rw / w) * 100}%`,
                  height: `${(rh / h) * 100}%`,
                }}
                onClick={() => setSelected(index)}
                onKeyDown={(event) => onKey(event, index)}
              />
            );
          })}
        </div>
        {hint && <p className="smp-hint">{hint}</p>}
        {methods.map((method, index) => (
          <div
            key={method.props.title}
            className="smp-panel"
            role="tabpanel"
            id={`smp-panel-${index}`}
            aria-labelledby={`smp-tab-${index}`}
            hidden={selected !== index}
          >
            <h3>{method.props.title}</h3>
            {method.props.children}
          </div>
        ))}
      </div>
    </>
  );
}

export default SharingMethodPicker;
