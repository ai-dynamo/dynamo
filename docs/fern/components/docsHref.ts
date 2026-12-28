/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

const ROOT = "/dynamo";
const SITE_PATH = /^\/dynamo(?=[/?#]|$)/;
const VERSION = /^(?:latest|dev|v\d+\.\d+\.\d+|v-\d+-\d+-\d+)$/;

export function parseDocsContext(pathname: string): { locale: string; version: string | null } {
  if (!SITE_PATH.test(pathname)) return { locale: "", version: null };

  const [, first, second] = pathname.split(/[?#]/, 1)[0].slice(ROOT.length).split("/", 3);
  const locale = first === "zh-CN" ? first : "";
  const segment = locale ? second : first;
  return { locale, version: segment && VERSION.test(segment) ? segment : null };
}

export function compareSemver(a: string, b: string): number {
  const left = a.replace(/^v-?/, "").split(/[.-]/).map(Number);
  const right = b.replace(/^v-?/, "").split(/[.-]/).map(Number);
  return left[0] - right[0] || left[1] - right[1] || left[2] - right[2];
}

const LATEST_LABEL = /\bLatest\s*\((v\d+\.\d+\.\d+)\)/;

// Fern's version switcher names the published default "Latest (vX.Y.Z)"; that
// tag can trail CURRENT_VERSION when main is bumped ahead of the release.
export function parseLatestVersionLabel(label: string): string | null {
  return LATEST_LABEL.exec(label)?.[1] ?? null;
}

export function resolveDocsHref(pathname: string, href: string): string {
  if (!SITE_PATH.test(href)) return href;
  const target = parseDocsContext(href);
  if (target.locale || target.version) return href;

  const { locale, version } = parseDocsContext(pathname);
  const prefix = ROOT + (locale ? `/${locale}` : "") + (version ? `/${version}` : "");
  return prefix + href.slice(ROOT.length);
}

export function isVersionAtLeast(pathname: string, minVersion: string, currentVersion: string): boolean {
  const { version } = parseDocsContext(pathname);
  if (version === "dev") return true;
  const active = !version || version === "latest" ? currentVersion : version;
  return compareSemver(active, minVersion) >= 0;
}
