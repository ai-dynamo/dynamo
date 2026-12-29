/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

"use client";

import { useEffect, useState } from "react";
import { ARTICLES, filterArticlesForPathname } from "./blog.data";
import { parseLatestVersionLabel } from "./docsHref";
import { CURRENT_VERSION } from "./releases.data";
import { VersionedLink, useDocsPathname } from "./VersionedLink";

// The release Latest serves, read from Fern's version switcher after mount.
// Falls back to CURRENT_VERSION during SSR or when no switcher is rendered.
function usePublishedLatestVersion(pathname: string): string {
  const [version, setVersion] = useState(CURRENT_VERSION);
  useEffect(() => {
    for (const el of document.querySelectorAll('[role="combobox"], button')) {
      const parsed = parseLatestVersionLabel(el.textContent ?? "");
      if (parsed) {
        setVersion(parsed);
        return;
      }
    }
    setVersion(CURRENT_VERSION);
  }, [pathname]);
  return version;
}

function ArrowIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M4 10h11M11 5l5 5-5 5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ExternalLinkIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M11 4h5v5M16 4l-7 7" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M15 11v4a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ArticleArt({ variant }: { variant: string }) {
  return (
    <div className={`dynamo-blog-art dynamo-blog-art--${variant}`} aria-hidden="true">
      <span className="dynamo-blog-art__grid" />
      <span className="dynamo-blog-art__orb dynamo-blog-art__orb--one" />
      <span className="dynamo-blog-art__orb dynamo-blog-art__orb--two" />
      {variant === "hillclimb" ? (
        <svg className="dynamo-blog-art__climb" viewBox="0 0 200 120" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path
            d="M10 96 H40 V72 H68 V58 H96 V52 H128 V30 H176"
            stroke="rgba(255,255,255,0.9)"
            strokeWidth="2.4"
            strokeLinecap="square"
          />
          <circle cx="40" cy="72" r="3.4" fill="#76b900" />
          <circle cx="68" cy="58" r="3.4" fill="#76b900" />
          <circle cx="96" cy="52" r="3.4" fill="#76b900" />
          <circle cx="128" cy="30" r="3.4" fill="#76b900" />
          <circle cx="150" cy="38" r="2.6" fill="rgba(255,255,255,0.45)" />
          <circle cx="82" cy="80" r="2.6" fill="rgba(255,255,255,0.45)" />
          <circle cx="176" cy="30" r="5.4" stroke="#76b900" strokeWidth="2" fill="none" />
          <path d="M22 104 l6 6 m0 -6 l-6 6" stroke="rgba(255,130,130,0.85)" strokeWidth="2" strokeLinecap="round" />
          <path d="M50 104 l6 6 m0 -6 l-6 6" stroke="rgba(255,130,130,0.85)" strokeWidth="2" strokeLinecap="round" />
        </svg>
      ) : (
        <>
          <span className="dynamo-blog-art__line dynamo-blog-art__line--one" />
          <span className="dynamo-blog-art__line dynamo-blog-art__line--two" />
        </>
      )}
      <span className="dynamo-blog-art__mark">D</span>
    </div>
  );
}

export function BlogLanding() {
  // Empty until hydration, so the server and first client paint both show the
  // current release's articles; pinned and dev versions refine after mount.
  const pathname = useDocsPathname();
  const publishedLatestVersion = usePublishedLatestVersion(pathname);
  const visibleArticles = filterArticlesForPathname(pathname || "/dynamo", publishedLatestVersion, ARTICLES);
  return (
    <div className="dynamo-blog-home">
      <section className="dynamo-blog-latest" id="latest" aria-labelledby="latest-heading">
        <div className="dynamo-blog-section-heading">
          <div className="dynamo-blog-section-heading__copy">
            <span className="dynamo-blog-kicker">From the team</span>
            <h2 id="latest-heading">Latest articles</h2>
            <p>Technical perspectives on distributed inference, performance, and the Dynamo ecosystem.</p>
          </div>
          <div className="dynamo-blog-section-heading__actions">
            <a
              className="dynamo-blog-button dynamo-blog-button--secondary"
              href="https://github.com/ai-dynamo/dynamo/subscription"
              target="_blank"
              rel="noopener noreferrer"
            >
              Subscribe on GitHub
              <ExternalLinkIcon />
            </a>
          </div>
        </div>

        <div className="dynamo-blog-grid">
          {visibleArticles.map((article) => (
            <article className="dynamo-blog-card" key={article.href}>
              <VersionedLink className="dynamo-blog-card__art-link" href={article.href} tabIndex={-1} aria-hidden="true">
                <ArticleArt variant={article.art} />
              </VersionedLink>
              <div className="dynamo-blog-card__body">
                <div className="dynamo-blog-card__topline">
                  <span>{article.category}</span>
                  <span>{article.readTime}</span>
                </div>
                <h3><VersionedLink href={article.href}>{article.title}</VersionedLink></h3>
                <p>{article.description}</p>
                <div className="dynamo-blog-card__footer">
                  <time>{article.date}</time>
                  <VersionedLink href={article.href} aria-label={`Read ${article.title}`}>
                    <ArrowIcon />
                  </VersionedLink>
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
