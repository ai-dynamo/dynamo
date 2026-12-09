/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Styles for SharingMethodPicker. Kept in a *Styles.tsx file so that
 * check_style_components.py guards the template literal.
 */

export const SHARING_PICKER_CSS = `
.smp {
  --smp-green:#76B900; --smp-green-dark:#3B6B00; --smp-tint:rgba(118,185,0,.10);
  --smp-border:#dfe2dc; --smp-surface:#f7f8f6; --smp-text:#1a1a1a; --smp-muted:#676c63;
  margin:20px 0;
}
.dark .smp {
  --smp-border:#2c3029; --smp-surface:#171916; --smp-text:#ededed; --smp-muted:#9ba095;
}
.smp-figure { position:relative; line-height:0; }
.smp-figure img { display:block; width:100%; height:auto; margin:0; border:0; }
.smp-figure p { margin:0; }
.smp-hit {
  position:absolute; padding:0; margin:0; border:0; border-radius:4.8% / 3.8%;
  background:transparent; cursor:pointer; transition:background-color .12s, box-shadow .12s;
}
.smp-hit:hover { background:var(--smp-tint); }
.smp-hit[aria-selected="true"] { box-shadow:0 0 0 3px var(--smp-green); background:var(--smp-tint); }
.smp-hit:focus-visible { outline:3px solid var(--smp-green-dark); outline-offset:2px; }
.smp-hint { margin:10px 0 0; color:var(--smp-muted); font-size:13px; line-height:1.4; }
.smp-panel {
  margin-top:12px; padding:4px 20px 6px; border:1px solid var(--smp-border);
  border-top:3px solid var(--smp-green); border-radius:10px; background:var(--smp-surface);
  color:var(--smp-text);
}
.smp-panel > h3 { margin:14px 0 10px; font-size:17px; }
`;
