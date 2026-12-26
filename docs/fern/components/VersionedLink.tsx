/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

"use client";

import { useEffect, useState, type ReactElement, type AnchorHTMLAttributes } from "react";
import { resolveDocsHref } from "./docsHref";

const subscribers = new Set<(pathname: string) => void>();
let observer: MutationObserver | undefined;
let lastPathname = "";

function onNavigate(): void {
  const pathname = window.location.pathname;
  if (pathname === lastPathname) return;
  lastPathname = pathname;
  for (const update of subscribers) update(pathname);
}

export function useDocsPathname(): string {
  // Keep the server and first client render neutral until hydration finishes.
  const [pathname, setPathname] = useState("");
  useEffect(() => {
    if (!observer) {
      // Fern replaces page content on soft navigation without firing popstate.
      lastPathname = window.location.pathname;
      observer = new MutationObserver(onNavigate);
      observer.observe(document.documentElement, { childList: true, subtree: true });
      window.addEventListener("popstate", onNavigate);
    }
    subscribers.add(setPathname);
    setPathname(window.location.pathname);
    return () => {
      subscribers.delete(setPathname);
      if (!subscribers.size) {
        observer?.disconnect();
        observer = undefined;
        window.removeEventListener("popstate", onNavigate);
      }
    };
  }, []);
  return pathname;
}

type VersionedLinkProps = AnchorHTMLAttributes<HTMLAnchorElement> & { href: string };

export function VersionedLink({ href, ...props }: VersionedLinkProps): ReactElement {
  const pathname = useDocsPathname();
  return <a {...props} href={pathname ? resolveDocsHref(pathname, href) : href} />;
}
