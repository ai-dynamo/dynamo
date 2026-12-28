/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Shared card styles for the two publication lists: EcosystemPublications
 * (partner articles) and ResearchPublications (papers). They live on separate
 * pages now, so the CSS cannot sit inside either one — both render this.
 *
 * Named *Styles.tsx deliberately: check_style_components.py guards CSS
 * template literals by that filename, so keeping the CSS here means it is
 * covered without having to name the file in the hook's pattern.
 *
 * Builds on the --dynamo-blog-* custom properties from BlogStyles.tsx, so a
 * page rendering this must render <BlogStyles /> too.
 */
const PUBLICATIONS_CSS = `
.dynamo-pubs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem;
}

.dynamo-pubs__card {
  display: flex;
  min-width: 0;
  flex-direction: column;
  gap: 0.6rem;
  padding: 1.1rem 1.2rem;
  border: 1px solid var(--dynamo-blog-rule);
  border-radius: 16px;
  background: var(--grayscale-a1);
  text-decoration: none;
  transition: border-color 180ms ease, box-shadow 180ms ease;
}

.dynamo-pubs__card:hover,
.dynamo-pubs__card:focus-visible {
  border-color: var(--dynamo-blog-green);
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.07);
}

.dark .dynamo-pubs__card:hover,
.dark .dynamo-pubs__card:focus-visible {
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.4);
}

.dynamo-pubs__top {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}

.dynamo-pubs__mark {
  display: grid;
  flex: none;
  place-items: center;
  width: 1.9rem;
  height: 1.9rem;
  overflow: hidden;
  border-radius: 7px;
  background: rgba(118, 185, 0, 0.14);
  color: var(--dynamo-blog-green);
  font-size: 0.78rem;
  font-weight: 750;
}

/* Logo tile. Most of these marks are dark on transparent and would vanish
   against the dark theme, so the tile keeps a light face in both themes and
   the logo sits on it the way a favicon sits in a browser tab. */
.dynamo-pubs__mark--logo {
  background: #fff;
  box-shadow: inset 0 0 0 1px var(--dynamo-blog-rule);
}

.dynamo-pubs__mark--logo img {
  display: block;
  width: 1.25rem;
  height: 1.25rem;
  object-fit: contain;
  /* Fern's prose styles give every <img> a ~25px vertical margin. Inside a
     30px tile that pushes the logo almost entirely out of the clip box and
     leaves a sliver along the bottom edge. */
  margin: 0 !important;
}

.dynamo-pubs__partner {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  color: var(--dynamo-blog-ink);
  font-size: 0.82rem;
  font-weight: 650;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.dynamo-pubs__date {
  flex: none;
  color: var(--dynamo-blog-muted);
  font-size: 0.75rem;
}

.dynamo-pubs__title {
  color: var(--dynamo-blog-ink);
  font-size: 0.94rem;
  font-weight: 550;
  line-height: 1.45;
}

.dynamo-pubs__card:hover .dynamo-pubs__title,
.dynamo-pubs__card:focus-visible .dynamo-pubs__title {
  color: var(--dynamo-blog-green);
}

/* Fern's prose styles give svg a display of block, which drops the arrow onto a
   line of its own beneath the title instead of trailing the last word. Keep the
   braces out of this comment: a closing one ends the rule early and silently
   drops every declaration after it. */
.dynamo-pubs__title svg {
  display: inline-block !important;
  width: 11px;
  height: 11px;
  margin-left: 0.3rem;
  vertical-align: baseline;
  opacity: 0.5;
}

/* The arrow rides with the last two characters of the title. Inline alone is
   not enough: on a title whose last line is full, the arrow is its own break
   opportunity and wraps to a line by itself. Latin words still wrap whole,
   since there is no break opportunity inside them. */
.dynamo-pubs__title-end {
  white-space: nowrap;
}

/* Second section on the page, so it needs air above it. */
.dynamo-pubs__section + .dynamo-pubs__section {
  margin-top: 4rem;
}

/* Venue chip. Papers have no publisher logo to show, and the venue is the more
   useful signal anyway, so it takes the place the logo tile holds above. */
.dynamo-pubs__venue {
  display: inline-flex;
  flex: none;
  align-items: center;
  padding: 0.16rem 0.5rem;
  border: 1px solid var(--dynamo-blog-rule);
  border-radius: 999px;
  color: var(--dynamo-blog-muted);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  white-space: nowrap;
}

.dynamo-pubs__group-label {
  margin: 0 0 0.9rem !important;
  color: var(--dynamo-blog-muted);
  font-size: 0.72rem !important;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.dynamo-pubs-featured {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1rem;
  margin-bottom: 2.75rem;
}

.dynamo-pubs-featured__card {
  position: relative;
  display: flex;
  min-width: 0;
  flex-direction: column;
  gap: 0.85rem;
  padding: 1.45rem 1.35rem 1.25rem;
  overflow: hidden;
  border: 1px solid rgba(118, 185, 0, 0.4);
  border-radius: 18px;
  background:
    linear-gradient(180deg, rgba(118, 185, 0, 0.1), rgba(118, 185, 0, 0) 60%),
    var(--grayscale-a1);
  text-decoration: none;
  transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
}

.dynamo-pubs-featured__card::before {
  position: absolute;
  top: 0;
  right: 0;
  left: 0;
  height: 3px;
  background: var(--dynamo-blog-green);
  content: "";
}

.dynamo-pubs-featured__card:hover,
.dynamo-pubs-featured__card:focus-visible {
  border-color: var(--dynamo-blog-green);
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.09);
  transform: translateY(-2px);
}

.dark .dynamo-pubs-featured__card:hover,
.dark .dynamo-pubs-featured__card:focus-visible {
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45);
}

.dynamo-pubs-featured__top {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}

.dynamo-pubs-featured__top .dynamo-pubs__mark {
  width: 2.6rem;
  height: 2.6rem;
  border-radius: 10px;
  font-size: 0.95rem;
}

.dynamo-pubs-featured__top .dynamo-pubs__mark--logo img {
  width: 1.7rem;
  height: 1.7rem;
}

.dynamo-pubs-featured__byline {
  display: flex;
  min-width: 0;
  flex-direction: column;
  gap: 0.1rem;
}

.dynamo-pubs-featured__title {
  color: var(--dynamo-blog-ink);
  font-size: 1.1rem;
  font-weight: 650;
  line-height: 1.35;
}

.dynamo-pubs-featured__summary {
  color: var(--dynamo-blog-muted);
  font-size: 0.86rem;
  line-height: 1.55;
}

.dynamo-pubs-featured__cta {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  margin-top: auto;
  padding-top: 0.35rem;
  color: var(--dynamo-blog-green);
  font-size: 0.8rem;
  font-weight: 650;
}

/* Same prose-svg override as the list title arrow. */
.dynamo-pubs-featured__cta svg {
  display: inline-block !important;
  width: 11px;
  height: 11px;
}

.dynamo-pubs-featured__card:hover .dynamo-pubs-featured__title,
.dynamo-pubs-featured__card:focus-visible .dynamo-pubs-featured__title {
  color: var(--dynamo-blog-green);
}


.dynamo-pubs__tags {
  margin-top: auto;
  color: var(--dynamo-blog-muted);
  font-size: 0.72rem;
}

.dynamo-pubs-toolbar {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  margin-bottom: 1.1rem;
}

.dynamo-pubs-filter {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}

.dynamo-pubs-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.3rem 0.7rem;
  border: 1px solid var(--dynamo-blog-rule);
  border-radius: 999px;
  background: transparent;
  color: var(--dynamo-blog-ink);
  font: inherit;
  font-size: 0.78rem;
  cursor: pointer;
  transition: border-color 150ms ease, background 150ms ease;
}

.dynamo-pubs-chip:hover {
  border-color: var(--dynamo-blog-green);
}

.dynamo-pubs-chip[aria-pressed="true"] {
  border-color: var(--dynamo-blog-green);
  background: rgba(118, 185, 0, 0.14);
  font-weight: 650;
}

.dynamo-pubs-chip__count {
  color: var(--dynamo-blog-muted);
  font-size: 0.7rem;
}

.dynamo-pubs-toolbar__meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  color: var(--dynamo-blog-muted);
  font-size: 0.78rem;
}

.dynamo-pubs-pagesize {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
}

.dynamo-pubs-pagesize select {
  padding: 0.2rem 0.4rem;
  border: 1px solid var(--dynamo-blog-rule);
  border-radius: 8px;
  background: transparent;
  color: var(--dynamo-blog-ink);
  font: inherit;
}

.dynamo-pubs-more {
  display: flex;
  justify-content: center;
  margin-top: 1.5rem;
}

.dynamo-pubs-totals {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  margin-bottom: 2rem;
}

.dynamo-pubs-totals button {
  padding: 0.45rem 0.9rem;
  border: 1px solid var(--dynamo-blog-rule);
  border-radius: 12px;
  background: transparent;
  color: var(--dynamo-blog-muted);
  font: inherit;
  font-size: 0.82rem;
  cursor: pointer;
  transition: border-color 150ms ease, background 150ms ease;
}

.dynamo-pubs-totals button:hover {
  border-color: var(--dynamo-blog-green);
}

.dynamo-pubs-totals button[aria-pressed="true"] {
  border-color: var(--dynamo-blog-green);
  background: rgba(118, 185, 0, 0.14);
}

.dynamo-pubs-totals strong {
  margin-right: 0.25rem;
  color: var(--dynamo-blog-ink);
  font-size: 1rem;
}

.dynamo-pubs__group-label--spaced {
  margin-top: 3.5rem !important;
}

.dynamo-pubs__group-note {
  margin: -0.4rem 0 0.8rem !important;
  color: var(--dynamo-blog-muted);
  font-size: 0.86rem;
}

.dynamo-pubs-toolbar__meta--solo {
  margin-bottom: 1.1rem;
}

.dynamo-pubs-more {
  gap: 0.6rem;
}

@media (max-width: 1024px) {
  .dynamo-pubs-featured { grid-template-columns: minmax(0, 1fr); }
}

@media (max-width: 768px) {
  .dynamo-pubs { grid-template-columns: minmax(0, 1fr); }
}
`;

/**
 * Trailing external-link arrow on a card title. Shared, because both lists use
 * it and a second copy is a second thing to drift.
 */
export function ExternalMark() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path
        d="M11 4h5v5M16 4l-7 7"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function PublicationsStyles() {
  return <style dangerouslySetInnerHTML={{ __html: PUBLICATIONS_CSS }} />;
}

export default PublicationsStyles;
