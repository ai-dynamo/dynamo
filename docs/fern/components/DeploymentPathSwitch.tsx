/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * DeploymentPathSwitch: the Kubernetes/Local toggle for the Deployment tab.
 *
 * The Deployment sidebar holds a Kubernetes section and a Local section. This
 * component adds a two-option toggle above them and shows only the chosen
 * section, so readers see both paths but follow one. The choice comes from the
 * URL (/kubernetes/ or /local/); on pages shared by both paths (Compatibility,
 * Agent Skills) it is the last path the reader visited, defaulting to
 * Kubernetes. Those shared pages sit in Kubernetes' Getting Started (their
 * frontmatter slugs keep their URLs) and Local's Getting Started links to them. Clicking the other option opens the matching page in that path
 * when one exists, otherwise its Getting Started page. If the sidebar markup
 * ever changes and the toggle cannot attach, both sections simply show.
 *
 * WHY A COMPONENT (not custom.js / main.css): hosted builds apply the shared
 * NVIDIA global theme, which replaces the project `js` and `css` from
 * docs.yml. Only page components reach production, so the styles live here
 * (with literal colors: main.css variables do not exist in production) and
 * the sidebar logic runs from this client component.
 *
 * USAGE: every page in the Deployment tab imports it once, right after the
 * frontmatter and any other imports, so the sidebar toggle works wherever a
 * reader lands. When you add a page to the Deployment tab, add it there too.
 *
 *   import { DeploymentPathSwitch } from `@/components/DeploymentPathSwitch`;
 *
 *   <DeploymentPathSwitch />
 *
 * (Backticks stand in for the double quotes the real page uses; see
 * LandingStyles.tsx for why.) On the Getting Started and Quickstart pages, pass
 * `current` and both hrefs to also show the toggle in the page body, for
 * readers who arrive from search. Hrefs are relative to the page, so they work
 * for every version and locale:
 *
 *   <DeploymentPathSwitch current="kubernetes" kubernetes="quickstart" local="../../local/getting-started/quickstart" />
 */
"use client";

import { useEffect } from "react";

type Path = "kubernetes" | "local";

const OPTIONS: { key: Path; slug: string; label: string; note: string }[] = [
  { key: "kubernetes", slug: "kubernetes", label: "Kubernetes", note: "Recommended" },
  { key: "local", slug: "local", label: "Local", note: "No Kubernetes" },
];

// Pages that exist under both paths at the same slug.
const MIRRORED = new Set([
  "getting-started",
  "getting-started/quickstart",
  "installation",
  "installation/install-dynamo",
  "model-deployment",
  "model-deployment/deploy-with-a-sidecar-engine",
  "model-deployment/lo-ra-adapters",
  "kv-aware-routing",
  "disaggregated-serving",
  "kv-cache-offloading",
  "kv-cache-offloading/other-integrations",
]);

// Pages shared by both paths, linked from Local's Getting Started.
const SHARED = ["reference/compatibility", "agent-skills/overview"];

const STORE_KEY = "dynamo-deployment-path";
const STYLE_ID = "dyn-path-toggle-css";

const CSS = `
.dyn-path-toggle {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px;
  padding: 4px;
  border: 1px solid var(--grayscale-a5, rgba(0, 0, 0, 0.12));
  border-radius: 10px;
  background: var(--grayscale-a2, rgba(0, 0, 0, 0.03));
}
.dyn-path-toggle a {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1px;
  padding: 7px 6px;
  border-radius: 7px;
  color: var(--grayscale-a11, #555);
  text-decoration: none !important;
  border-bottom: 0 !important;
  transition: background-color 0.15s ease, color 0.15s ease;
}
.dyn-path-toggle a:hover {
  color: var(--grayscale-a12, #111);
  background: rgba(118, 185, 0, 0.10);
}
.dyn-path-toggle a:focus-visible {
  outline: 2px solid #76B900;
  outline-offset: 1px;
}
.dyn-path-toggle a.dyn-active {
  color: var(--grayscale-a12, #111);
  background: #fff;
  box-shadow: 0 0 0 1px #76B900, 0 1px 2px rgba(0, 0, 0, 0.08);
}
.dark .dyn-path-toggle a.dyn-active {
  color: #fff;
  background: rgba(255, 255, 255, 0.06);
}
.dyn-path-toggle-label {
  font-size: 14px;
  font-weight: 600;
  line-height: 1.2;
}
.dyn-path-toggle-note {
  font-size: 11px;
  line-height: 1.2;
  color: var(--grayscale-a10, #777);
}
.dyn-path-toggle a.dyn-active .dyn-path-toggle-note {
  color: #76B900;
}
.dyn-path-toggle--page {
  max-width: 360px;
  margin: 0 0 1.5rem;
}
.dyn-path-toggle-item {
  padding-right: 0.75rem;
}
.dyn-path-section.dyn-path-hidden,
.dyn-path-section > .fern-sidebar-heading {
  display: none !important;
}
`;

function remember(slug: string) {
  try {
    window.localStorage.setItem(STORE_KEY, slug);
  } catch {
    /* storage blocked: fall back to the default */
  }
}

function recalled(): string | null {
  try {
    return window.localStorage.getItem(STORE_KEY);
  } catch {
    return null;
  }
}

// The section <li> whose heading is `label` and that links to the path's
// Getting Started page (so a same-named section in another tab never matches).
function sectionItem(root: Element, label: string, slug: string): HTMLElement | null {
  for (const li of Array.from(root.children)) {
    const heading = li.querySelector(":scope > .fern-sidebar-heading .fern-sidebar-heading-content");
    if (heading == null || heading.textContent?.trim() !== label) continue;
    if (li.querySelector(`a[href*="/${slug}/getting-started"]`) != null) return li as HTMLElement;
  }
  return null;
}

function renderSidebar(root: Element, items: Record<string, HTMLElement>) {
  const m = window.location.pathname.match(/^(.*?\/)(kubernetes|local)\/(.*?)\/?$/);
  let active: string;
  if (m != null) {
    active = m[2];
    remember(active);
  } else {
    // "cli" is the value stored before the Local section moved to /local/.
    const last = recalled();
    active = last === "local" || last === "cli" ? "local" : "kubernetes";
  }
  // Base URL (version and locale included) from the section's own links.
  const link = items.kubernetes.querySelector('a[href*="/kubernetes/"]');
  if (link == null) return;
  const base = `${(link.getAttribute("href") ?? "").split("/kubernetes/")[0]}/`;
  const page = m != null && MIRRORED.has(m[3]) ? m[3] : "getting-started";

  let toggleItem = root.querySelector(":scope > li.dyn-path-toggle-item");
  if (toggleItem == null) {
    toggleItem = document.createElement("li");
    toggleItem.className = "dyn-path-toggle-item";
    const toggle = document.createElement("div");
    toggle.className = "dyn-path-toggle";
    toggle.setAttribute("role", "group");
    toggle.setAttribute("aria-label", "Deployment path");
    for (const o of OPTIONS) {
      const a = document.createElement("a");
      a.dataset.path = o.slug;
      const label = document.createElement("span");
      label.className = "dyn-path-toggle-label";
      label.textContent = o.label;
      const note = document.createElement("span");
      note.className = "dyn-path-toggle-note";
      note.textContent = o.note;
      a.append(label, note);
      a.addEventListener("click", () => remember(o.slug));
      toggle.append(a);
    }
    toggleItem.append(toggle);
  }
  // Keep the toggle directly above the two path sections.
  if (toggleItem.nextElementSibling !== items.kubernetes) items.kubernetes.before(toggleItem);
  for (const a of Array.from(toggleItem.querySelectorAll<HTMLAnchorElement>("a"))) {
    const on = a.dataset.path === active;
    const href = `${base}${a.dataset.path}/${page}`;
    if (a.getAttribute("href") !== href) a.setAttribute("href", href);
    a.classList.toggle("dyn-active", on);
    if (on) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  }
  for (const o of OPTIONS) {
    items[o.slug].classList.add("dyn-path-section");
    items[o.slug].classList.toggle("dyn-path-hidden", o.slug !== active);
  }
  // Local's Getting Started lists Compatibility and Agent Skills as plain
  // links (the pages live under Kubernetes). index.yml can only give them a
  // fixed /dynamo/dev/ href, so point them at this version and language.
  for (const a of Array.from(items.local.querySelectorAll<HTMLAnchorElement>("a[href]"))) {
    const href = a.getAttribute("href") ?? "";
    const shared = SHARED.find((p) => href.endsWith(`/${p}`));
    if (shared == null) continue;
    if (href !== `${base}${shared}`) a.setAttribute("href", `${base}${shared}`);
    // Fern only marks real pages active; mark the link for its page (any
    // Agent Skills page for the Agent Skills link).
    const here = window.location.pathname.replace(/\/$/, "");
    const section = shared.split("/")[0] === "agent-skills" ? `${base}agent-skills/` : null;
    const state = here === `${base}${shared}` || (section != null && `${here}/`.startsWith(section)) ? "active" : "inactive";
    if (a.dataset.state !== state) a.dataset.state = state;
  }
  // On a shared page Fern's breadcrumb names the section the page lives in
  // (Kubernetes); follow the reader's path instead.
  if (m == null && active === "local") {
    for (const a of Array.from(document.querySelectorAll<HTMLAnchorElement>("a.fern-breadcrumb-item"))) {
      const href = a.getAttribute("href") ?? "";
      if (!href.includes("/kubernetes/")) continue;
      a.setAttribute("href", href.replace("/kubernetes/", "/local/"));
      if (a.textContent === "Kubernetes") a.textContent = "Local";
    }
  }
}

function sync() {
  // The page's own <style> goes away when the reader navigates to a page in
  // another tab and back, so keep a copy in <head> for the sidebar.
  if (document.getElementById(STYLE_ID) == null) {
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = CSS;
    document.head.append(style);
  }
  document.querySelectorAll("ul.fern-sidebar-group").forEach((root) => {
    const kubernetes = sectionItem(root, "Kubernetes", "kubernetes");
    const local = sectionItem(root, "Local", "local");
    if (kubernetes != null && local != null) renderSidebar(root, { kubernetes, local });
  });
}

// Installed once per window. Fern navigates without full page loads and can
// re-render the sidebar, so re-sync after DOM changes (one pass per frame).
function installSidebarToggle() {
  const w = window as unknown as { __dynPathToggle?: boolean };
  if (w.__dynPathToggle) {
    sync();
    return;
  }
  w.__dynPathToggle = true;
  let queued = false;
  const schedule = () => {
    if (queued) return;
    queued = true;
    window.requestAnimationFrame(() => {
      queued = false;
      sync();
    });
  };
  schedule();
  new MutationObserver(schedule).observe(document.documentElement, { childList: true, subtree: true });
}

export function DeploymentPathSwitch(props: { current?: Path; kubernetes?: string; local?: string }) {
  useEffect(() => {
    installSidebarToggle();
  }, []);

  const style = <style dangerouslySetInnerHTML={{ __html: CSS }} />;
  if (props.current == null || props.kubernetes == null || props.local == null) return style;
  return (
    <>
      {style}
      <div className="dyn-path-toggle dyn-path-toggle--page" role="group" aria-label="Deployment path">
        {OPTIONS.map((o) => {
          const on = o.key === props.current;
          return (
            <a
              key={o.key}
              href={props[o.key]}
              className={on ? "dyn-active" : undefined}
              aria-current={on ? "true" : undefined}
              onClick={() => remember(o.slug)}
            >
              <span className="dyn-path-toggle-label">{o.label}</span>
              <span className="dyn-path-toggle-note">{o.note}</span>
            </a>
          );
        })}
      </div>
    </>
  );
}
