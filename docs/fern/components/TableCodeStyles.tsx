/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Keeps inline code in table cells whole.
 *
 * The shared NVIDIA theme sets word-break: break-word and overflow-wrap:
 * anywhere on table code, so auto table layout squeezes a field-name column
 * until names split mid-word. This lets a name wrap only when it is wider than
 * the whole column.
 *
 * A page-level <style> block, like ReferenceStyles.tsx, because the theme
 * replaces main.css at publish. The extra .fern-table-root class outranks the
 * theme selector regardless of stylesheet order. See README.md for usage.
 */
const TABLE_CODE_CSS = `
.fern-table-root .fern-table td code {
    word-break: normal;
    overflow-wrap: break-word;
}
`;

export function TableCodeStyles() {
  return <style>{TABLE_CODE_CSS}</style>;
}
