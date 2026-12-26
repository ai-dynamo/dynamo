<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Fern Custom Components

Components registered through `experimental.mdx-components: ./components` in
[`docs.yml`](../docs.yml). This file holds their page-usage examples.

## Why The Examples Live Here And Not In The Components

Fern's bundler scans every component source for import specifiers and treats
anything that is neither relative nor in its allowlist (`react`, `react-dom`,
`@mdx-js/react`, `next`) as a third-party dependency, then shells out to
`npx rolldown` to bundle it — a registry download on every docs build.

The scan is a regular expression over raw text. It does not skip comments. A
usage example written in a docblock is therefore indistinguishable from a real
dependency, and three of them were enough to make docs previews fail
intermittently with `rolldown exited with code 127` and
`ERR_MODULE_NOT_FOUND`.

The scan only looks at `.js`, `.jsx`, `.ts` and `.tsx`. Markdown is invisible to
it, so examples here can use ordinary syntax and stay copy-pasteable.
`../scripts/check_component_imports.py` enforces that no component source
carries a quoted non-relative specifier, in code or in a comment.

## Page Usage

Import the component, then place it in the page body. Ambient use without an
import renders `Unsupported JSX tag`. The `@/` prefix resolves to the `fern/`
root and is rewritten to a relative path at publish time.

### RecipeStyles

Once per recipe/benchmark page, and on the two landing READMEs, immediately
after the frontmatter.

```mdx
import { RecipeStyles } from "@/components/RecipeStyles";

<RecipeStyles />
```

### RecipeCount

On the Recipes overview only, inline where a count appears. It counts the
page's `[data-recipe-card]` elements, or the target ids in their
`data-targets`, after the page loads.

```mdx
import { RecipeCount } from "@/components/RecipeCount";

<h3><RecipeCount of="families" /> model families</h3>
<strong><RecipeCount of="configurations" /></strong>
```

### ReferenceStyles

Once per Reference page that uses the Reference components, immediately after
the frontmatter.

```mdx
import { ReferenceStyles } from "@/components/ReferenceStyles";

<ReferenceStyles />
```

### LandingStyles

Once on `welcome.mdx` and `community/README.mdx`, immediately after the
imports.

```mdx
import { LandingStyles } from "@/components/LandingStyles";

<LandingStyles />
```

### BlogStyles

Once on the digest landing page and every article page, immediately after the
imports.

```mdx
import { BlogStyles } from "@/components/BlogStyles";

<BlogStyles />
```

### TableCodeStyles

Once on each Planner page whose tables hold long identifiers, immediately
after the imports. Stops field names in table cells from splitting mid-word.

```mdx
import { TableCodeStyles } from "@/components/TableCodeStyles";

<TableCodeStyles />
```

### TerminalDemo

Props are documented in the component's own header.

`src` must be a path relative to the page, because that is the only form Fern
rewrites to the published asset URL. A site-absolute path starting from the
docs root is rewritten by nothing and reaches the browser verbatim, where it
404s — the same shape as the regression that blanked the Home hero mark in
#12373. `scripts/check_asset_paths.py` rejects that form, and this file is now
inside its scan, so the example below is enforced rather than merely stated.

```mdx
import { TerminalDemo } from "@/components/TerminalDemo";

<TerminalDemo
  src="../../assets/hero-demo-25.cast"
  startAt={0}
  endAt={18}
  idleTimeLimit={2}
  speed={1.2}
/>
```

### SharingMethodPicker

A figure whose panels act as tabs: clicking a panel shows its explanation
underneath. Used on the GPU Sharing overview. The page supplies the `<img>`,
so Fern rewrites its relative path, and one `SharingMethod` of Markdown per
panel, so the text stays in the page source. `regions` gives each panel's
`[x, y, width, height]` in the figure's viewBox units, in the same order as the
`SharingMethod` children.

```mdx
import { SharingMethodPicker, SharingMethod } from "@/components/SharingMethodPicker";

<SharingMethodPicker
  size={[1096, 396]}
  regions={[[24, 62, 250, 318], [290, 62, 250, 318]]}
  initial={0}
  hint="Select a method in the figure to read how it works."
>
<img src="../../../assets/img/figure.svg" alt="..." />
<SharingMethod title="First">

Markdown for the first panel.

</SharingMethod>
<SharingMethod title="Second">

Markdown for the second panel.

</SharingMethod>
</SharingMethodPicker>
```

### SlimeRLLoop

On the Slime Integration overview only. It takes no props and renders its own
styles from `SlimeRLLoopStyles.tsx`. It lists the integration's parts, then
steps from the two-box RL loop to Slime with Dynamo, using the layout that
`SlimeIntegrationMap` uses for the tutorial.

```mdx
import { SlimeRLLoop } from "@/components/SlimeRLLoop";

<SlimeRLLoop />
```

### SlimeClusterMap

On the Slime Integration overview only. It takes no props and renders its own
styles from `SlimeClusterMapStyles.tsx`. It is the overview's system diagram,
laid out like the system-design diagram from the Slime docs review: the two
operators on top, KubeRay's Ray cluster on the left, Dynamo's inference Pods
on the right, and the shared volume below, each box colored by its owner,
with the rollout, engine-control, and weight paths drawn between them. Two
buttons, DynamoGraphDeployment and RayJob, each blur the parts that object
doesn't involve and play what happens after you apply it, step by step, with
packets moving along the arrows and Pods appearing when their step creates
them. Its Pods and paths follow the Slime tutorial pages.

```mdx
import { SlimeClusterMap } from "@/components/SlimeClusterMap";

<SlimeClusterMap />
```

### SlimeIntegrationMap

On the Slime Integration overview only. It takes no props and renders its own
styles from `SlimeIntegrationMapStyles.tsx`. Its numbers follow the Slime
tutorial pages, so update the component when the tutorial's run changes. It
shows KV-aware routing, which the tutorial's DynamoGraphDeployment doesn't turn
on, so the page says so next to it.

```mdx
import { SlimeIntegrationMap } from "@/components/SlimeIntegrationMap";

<SlimeIntegrationMap />
```

### SlimeRoutingChart

On the Slime Serve Inference page only, under Routing. It takes no props and
renders its own styles from `SlimeRoutingChartStyles.tsx`. Two column charts
compare KV-aware routing with round-robin over the 10 steps of two runs of
Slime's ReTool example: the prompt tokens that the engines computed, and each
rollout's time. Hovering or focusing a step shows both values, and a
collapsed table lists every value. The page's `<llms-only>` table repeats the
numbers, so change both together.

```mdx
import { SlimeRoutingChart } from "@/components/SlimeRoutingChart";

<SlimeRoutingChart />
```

### NemoRLLoop

On the NeMo RL Integration overview only. It takes no props and renders its own
styles from `NemoRLLoopStyles.tsx`. It lists the integration's parts, then steps
from the two-box RL loop to NeMo RL with `policy.generation.dynamo: true`. The
last step switches between NeMo RL alone and NeMo RL with Dynamo and lists what
changes. It names no platform. Its numbers follow the NeMo RL tutorial pages.

```mdx
import { NemoRLLoop } from "@/components/NemoRLLoop";

<NemoRLLoop />
```

### NemoRLPlatformMap

On the NeMo RL Integration overview only. It takes no props and renders its own
styles from `NemoRLPlatformMapStyles.tsx`. It draws the Ray cluster that the
tutorial's training job runs, in `NemoRLRound`'s arrangement, and a platform
toggle redraws what surrounds it on Kubernetes, on Slurm, and on one machine:
what you run, what starts the cluster, where the files live, and where the log
goes. Play walks through that platform's launch steps. Its facts follow the
NeMo RL tutorial pages, so update the component when they change.

```mdx
import { NemoRLPlatformMap } from "@/components/NemoRLPlatformMap";

<NemoRLPlatformMap />
```

### NemoRLRound

On the NeMo RL Integration overview only. It takes no props and renders its own
styles from `NemoRLRoundStyles.tsx`. Owner cards for Dynamo, NeMo RL, and Ray sit
above a diagram of the Ray cluster, and Play animates one GRPO step of the
tutorial's run: rollouts through the Dynamo frontend's KV router to two vLLM
engines, scoring, training while the engines generate the next batch, and the
NCCL weight sync that empties the engines' KV caches. A counter steps through the
run's 25 steps with each step's real mean reward. It names no platform. Its
numbers follow the NeMo RL tutorial pages, so update the component when the
tutorial's run changes.

```mdx
import { NemoRLRound } from "@/components/NemoRLRound";

<NemoRLRound />
```

## Generated Modules

`nightly-selector-data.generated.ts` is gitignored and rebuilt by the docs
workflow on every publish, so neither the install selectors nor the Release
Artifacts nightly ledger serves a pin that a human forgot to refresh.
`install-selector-data.ts` and `NightlyBuilds.tsx` both import it, so a fresh
clone has no module to resolve until it is generated once:

```bash
python3 docs/fern/scripts/gen_nightly_selector.py            # real data, needs network
python3 docs/fern/scripts/gen_nightly_selector.py --offline  # empty module, no network
```

The offline form writes a valid empty module; the selectors then render their
"not currently available" state for the nightly channel, and the ledger panel
renders the same state. Without `--offline` the generator fails rather than
write a module that resolved nothing — an unreachable required wheel index, no
selector rows, or fewer than `NIGHTLY_LEDGER_BUILDS` complete ledger rows — so a
publish cannot replace live nightly rows with nothing, blank the ledger, or
strip every wheel command.

A ledger row is written only for a night whose `ai-dynamo` and
`ai-dynamo-runtime` wheels both published, because `ai-dynamo` pins the runtime
wheel to the same version. `kvbm` is reported when that night published it and is
never required: it was removed in v1.8.0. The ledger and
the selectors' `latest` rows resolve from that same installable wheel set, so the
ledger is never older than they are; it can be newer, because a `latest` row
falls back to the wheel of its own container-tag night when a backend pin moved
since.

`simulate_docs_website.sh` generates its own empty copy into the scratch
checkout via `--out`, so running the composition check leaves the module here
alone.

`events.generated.ts` and `publisher-logos.generated.ts` are committed instead,
refreshed by their own workflows, and need no local step.

## Adding A Component

- No third-party dependencies. There is no `package.json` alongside `fern/`, so
  anything outside Fern's allowlist has to be loaded at runtime instead — see
  `TerminalDemo.tsx`, which pulls asciinema-player from a CDN for this reason.
- Put the usage example in this file, not in the component's docblock.
- CSS bundles that must survive the production theme go in a page-level
  `<style>` block. Use `dangerouslySetInnerHTML` when the CSS contains `>`
  child combinators or `&`, as `RecipeStyles`, `LandingStyles` and `BlogStyles`
  do.
- Keep backticks out of any string inside a CSS template literal, comments
  included. A raw backtick closes the literal and the file stops compiling.
