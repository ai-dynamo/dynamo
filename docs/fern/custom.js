/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Reference-page click-to-copy: [data-dynref-copy] buttons (styled by
// ReferenceStyles.tsx) copy their payload, flash the .dynref-copied state,
// and swap their label to "Copied" for 1.2s. Buttons must carry plain-text
// labels — the swap replaces textContent.
(() => {
  if (typeof document === "undefined") return;
  document.addEventListener("click", (event) => {
    const el = event.target.closest("[data-dynref-copy]");
    if (!el || !navigator.clipboard) return;
    navigator.clipboard.writeText(el.getAttribute("data-dynref-copy"));
    if (el.dataset.dynrefRestore === undefined) {
      // Narrow chips (short tags) would GROW to fit "Copied", causing a width
      // jump — for those, the glyph flip + green state is the whole feedback.
      const swapText = el.offsetWidth >= 72;
      el.dataset.dynrefRestore = el.textContent;
      el.style.minWidth = `${el.offsetWidth}px`;
      if (swapText) el.textContent = "Copied";
      el.classList.add("dynref-copied");
      window.setTimeout(() => {
        if (swapText) el.textContent = el.dataset.dynrefRestore;
        delete el.dataset.dynrefRestore;
        el.style.minWidth = "";
        el.classList.remove("dynref-copied");
      }, 1200);
    }
  });
})();

// Hash deep-links into closed accordions: when the URL hash targets an anchor
// (e.g. #v120) that lives inside — or immediately before — a closed <details>
// accordion, open it and re-scroll the anchor into view. Generic: no
// page-specific ids; runs on load, on every hashchange, and (because the app
// hydrates after DOMContentLoaded) via a self-disconnecting MutationObserver
// that waits for the anchor to appear.
(() => {
  if (typeof document === "undefined") return;

  // Returns true once the anchor exists (whether or not an accordion needed
  // opening), so pending observers know to stand down.
  function openAccordionForHash() {
    const hash = window.location.hash;
    if (!hash || hash.length < 2) return true;
    const el = document.getElementById(hash.slice(1));
    if (el == null) return false;

    // Ancestor <details> first; otherwise the first <details> among the next
    // few forward siblings (anchor placed just before its accordion).
    let details = el.closest("details");
    if (details == null) {
      let sibling = el.nextElementSibling;
      for (let i = 0; i < 3 && sibling != null; i += 1) {
        const candidate =
          sibling.tagName === "DETAILS" ? sibling : sibling.querySelector("details");
        if (candidate != null) {
          details = candidate;
          break;
        }
        sibling = sibling.nextElementSibling;
      }
    }

    if (details != null && !details.open) {
      details.open = true;
      window.requestAnimationFrame(() => {
        el.scrollIntoView();
      });
      // Hydration (and the accordion's own hash rewrite) can reset the
      // scroll position after our first scroll — re-scroll once, later, if
      // the anchor fell back out of view.
      window.setTimeout(() => {
        const box = el.getBoundingClientRect();
        if (box.top < 0 || box.top > window.innerHeight) {
          el.scrollIntoView();
        }
      }, 400);
    }

    return true;
  }

  let observer = null;
  let observerDeadline = null;

  function stopObserving() {
    if (observer != null) {
      observer.disconnect();
      observer = null;
    }
    if (observerDeadline != null) {
      window.clearTimeout(observerDeadline);
      observerDeadline = null;
    }
  }

  // Try now; if the anchor is not rendered yet (client hydration), watch the
  // DOM until it appears, giving up after 10s so the observer never lingers.
  function openAccordionWhenReady() {
    stopObserving();
    if (openAccordionForHash()) return;

    observer = new MutationObserver(() => {
      if (openAccordionForHash()) stopObserving();
    });
    observer.observe(document.documentElement, { childList: true, subtree: true });
    observerDeadline = window.setTimeout(stopObserving, 10000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", openAccordionWhenReady);
  } else {
    openAccordionWhenReady();
  }
  window.addEventListener("hashchange", openAccordionWhenReady);
})();

// Deployment path toggle: the Deployment sidebar holds a Kubernetes section
// and a Local section. Show a two-option toggle above them and only the
// chosen section, so readers see both paths but follow one. The choice comes
// from the URL (/kubernetes/ or /cli/); on pages shared by both paths
// (Compatibility, Agent Skills) it is the last path the reader visited,
// defaulting to Kubernetes. Clicking the other option opens the matching page
// in that path when one exists, otherwise its Getting Started page. Without
// this script both sections show, so nothing is lost if Fern's markup changes.
(() => {
  if (typeof document === "undefined") return;

  const PATHS = [
    { key: "kubernetes", label: "Kubernetes", note: "Recommended" },
    { key: "cli", label: "Local", note: "One machine" },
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
  const STORE_KEY = "dynamo-deployment-path";

  function remember(key) {
    try {
      window.localStorage.setItem(STORE_KEY, key);
    } catch (e) {
      /* storage blocked: fall back to the default */
    }
  }
  function recalled() {
    try {
      return window.localStorage.getItem(STORE_KEY);
    } catch (e) {
      return null;
    }
  }

  // The section <li> whose heading is `label` and that links to `path`'s
  // Getting Started page (so a same-named section in another tab never matches).
  function sectionItem(root, label, key) {
    for (const li of root.children) {
      const heading = li.querySelector(":scope > .fern-sidebar-heading .fern-sidebar-heading-content");
      if (heading == null || heading.textContent.trim() !== label) continue;
      if (li.querySelector(`a[href*="/${key}/getting-started"]`) != null) return li;
    }
    return null;
  }

  function render(root, items) {
    const path = window.location.pathname;
    const m = path.match(/^(.*?\/)(kubernetes|cli)\/(.*?)\/?$/);
    let active;
    if (m != null) {
      active = m[2];
      remember(active);
    } else {
      active = recalled() === "cli" ? "cli" : "kubernetes";
    }
    // Base URL (version and locale included) from the section's own links.
    const link = items.kubernetes.querySelector('a[href*="/kubernetes/"]');
    const base = link.getAttribute("href").split("/kubernetes/")[0] + "/";
    const page = m != null && MIRRORED.has(m[3]) ? m[3] : "getting-started";

    let toggleItem = root.querySelector(":scope > li.dyn-path-toggle-item");
    if (toggleItem == null) {
      toggleItem = document.createElement("li");
      toggleItem.className = "dyn-path-toggle-item";
      const toggle = document.createElement("div");
      toggle.className = "dyn-path-toggle";
      toggle.setAttribute("role", "group");
      toggle.setAttribute("aria-label", "Deployment path");
      for (const p of PATHS) {
        const a = document.createElement("a");
        a.dataset.path = p.key;
        const label = document.createElement("span");
        label.className = "dyn-path-toggle-label";
        label.textContent = p.label;
        const note = document.createElement("span");
        note.className = "dyn-path-toggle-note";
        note.textContent = p.note;
        a.append(label, note);
        a.addEventListener("click", () => remember(p.key));
        toggle.append(a);
      }
      toggleItem.append(toggle);
      root.prepend(toggleItem);
    }
    for (const a of toggleItem.querySelectorAll("a")) {
      const on = a.dataset.path === active;
      a.href = `${base}${a.dataset.path}/${page}`;
      a.classList.toggle("dyn-active", on);
      if (on) a.setAttribute("aria-current", "true");
      else a.removeAttribute("aria-current");
    }
    for (const p of PATHS) {
      items[p.key].classList.add("dyn-path-section");
      items[p.key].classList.toggle("dyn-path-hidden", p.key !== active);
    }
  }

  function sync() {
    queued = false;
    document.querySelectorAll("ul.fern-sidebar-group").forEach((root) => {
      const items = {
        kubernetes: sectionItem(root, "Kubernetes", "kubernetes"),
        cli: sectionItem(root, "Local", "cli"),
      };
      if (items.kubernetes != null && items.cli != null) render(root, items);
    });
  }
  let queued = false;
  function schedule() {
    if (queued) return;
    queued = true;
    window.requestAnimationFrame(sync);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule);
  } else {
    schedule();
  }
  // Fern navigates without full page loads and can re-render the sidebar,
  // so re-sync after DOM changes (batched to one pass per frame).
  new MutationObserver(schedule).observe(document.documentElement, {
    childList: true,
    subtree: true,
  });
})();
