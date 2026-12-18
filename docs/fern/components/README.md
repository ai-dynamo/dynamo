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

### DiffusionCatalog

The diffusion overview's searchable, filterable card grid. Keep card markup, provider images, and
the single native sidebar-page link per card in MDX so Fern can rewrite them. The component injects
scoped styles on the server, including dark mode, keyboard focus, and reduced-motion support. Its
neutral panels, fields, and pill chips mirror the Reference palette (`ReferenceStyles`, the
`CompatibilityHero` select, and the `.dynamo-chip-*` tints in `main.css`). Each card's modality
color marks a 3px top bar, drawn like the site's inset accent bars on recommended recipe rows and
the active sidebar link, and its type badge. The badge sits top right, a size above the other
chips, with the main catalog's icon for the destination page; on narrow cards, a container query
moves it onto its own line. Backend chips carry per-backend tints, experimental entries use the
dashed-amber badge, and hover and focus states use green.
`DiffusionCatalogControls` reads the rendered card metadata and visible labels
for type, backend, provider, weight size, and experimental-status filters. Search includes card
text, model IDs, and source paths; sorting supports names, labels, and numeric weight sizes. It
reorders the native cards so keyboard and screen-reader order follow the visual order. All cards
remain readable without JavaScript, and no model metadata is fetched in the browser.

```mdx
import { DiffusionCatalog } from "@/components/DiffusionCatalog";

<DiffusionCatalog>
  {/* Native card markup; see pages/recipes/examples/diffusion-overview.mdx. */}
</DiffusionCatalog>
```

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

### ExamplesCatalog

The main Examples overview owns the catalog metadata and its version-aware card links.
Subsection overview pages mirror only their topic's cards, without the topic label, and pass
`topicFilter={false}` to drop the single-option Topic filter; tests enforce parity. The component
adds search and topic/platform/backend filters to either page shape. Each filter is a row of
toggle chips, like the quickstart selectors: chips in one row combine with OR, rows combine with
AND, and **All** clears its row. A row with only one option on the page stays hidden. The panel
ends with the result count, a removable chip for each active selection, and **Reset filters**.
Options come from the cards' MDX props on the server, so the rows render before hydration. Its
styles match `DiffusionCatalog`: each topic tints the card's icon tile, topic label, arrow, and
glow, backend chips reuse the diffusion catalog's tints, and hover and focus states use green.
Topic chips show the compact labels in `EXAMPLE_TOPIC_SHORT_LABELS`, each a part of the full topic
label, which stays the accessible name and tooltip. `ExampleTargets` renders an outlined
Kubernetes or Local / CLI tag for each platform, then one chip per backend with a glyph for each
platform it runs on, from the card's `platform:backend` pairs. The chips share one flat row, so
each wraps only when it no longer fits.

```mdx
import { ExamplesCatalog } from "@/components/ExamplesCatalog";
import { ExampleTargets } from "@/components/ExampleTargets";

<ExamplesCatalog>

<div className="dynamo-example-card" data-example="aggregated" data-topic="basic-serving" data-topic-label="Basic Serving" data-targets="kubernetes:vllm local:vllm" data-keywords="agg.sh agg.yaml">

<span className="dynamo-example-icon"><Icon icon="cube" /></span>

<p className="dynamo-example-topic">Basic Serving</p>

### Aggregated Serving

Frontend and aggregated workers.

<ExampleTargets targets="kubernetes:vllm local:vllm" />

<a className="dynamo-example-card-link" href="aggregated.mdx">Open Aggregated Serving example</a>

</div>

</ExamplesCatalog>
```

See [Authoring Examples](../pages/recipes/examples/_catalog/README.md) for the card contract.

### ExampleSelector

Use once on a deployment example page. Each option names a DGD/DGDR or launch-script source bundle; the component
selects the platform, backend, and (when there are multiple choices) the example in one panel.
It reuses the local installation selector's styles and leaves the selected source blocks open.

```mdx
import { ExampleSelector } from "@/components/ExampleSelector";

<ExampleSelector
  variants={[
    {"id": "kubernetes-vllm-agg", "target": "kubernetes:vllm", "label": "agg.yaml", "description": "Aggregated serving"}
  ]}
>

<div className="dynamo-example-variant" data-example-variant="kubernetes-vllm-agg">

<Code src="../../../../../examples/backends/vllm/deploy/agg.yaml" title="agg.yaml" language="yaml" maxLines={0} />

</div>

</ExampleSelector>
```

Keep source blocks and links in MDX, rather than passing their contents through component props.
The first valid target is open in the server-rendered HTML; changing a row switches the source
bundle in place. Unavailable backend/platform combinations cannot be selected.

Only deployment manifests and launch scripts belong in the picker. Supporting files stay out of the
selector and its code blocks for now. Singleton rows use the selected button style, not plain text;
clicking an already-selected axis does not reset the example choice.

Every embedded YAML manifest renders through `DeploymentCustomizer` (below), so example pages need
no extra markup for it.

### DeploymentCustomizer

Tailors a Kubernetes manifest in the browser. Readers choose the model (any Hugging Face ID, or a
suggestion), the image registry and tag, replicas, GPUs, and nodes per component, environment
variables, a shared model-cache PVC with a download Job, and how the Hugging Face token Secret is
created. The viewer highlights YAML and shell, marks changed lines, shows a diff, and copies or
downloads each output: the edited manifest, any generated Secret or `model-cache.yaml`, and deploy
steps. Edits rewrite only the lines they touch, so comments, key order, and quoting survive.

The customizer reads the manifest from the `CodeBlock` element Fern renders for a `<Code src>`
embed. The source therefore stays a native embed: Fern resolves the file for each docs version, and
the page's Markdown twin keeps the original file. If a manifest cannot be read or customized, the
native code block renders instead.

A paragraph holding only a link to the embedded file, such as
``[Source: `agg.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/…/agg.yaml)`` directly before
the embed, moves into the customizer header. The URL path must end with the embed's `title`, so
other links stay in place, and the paragraph renders again on fallback.

The panel keeps the model, image, scale, template variables, and deploy names in view. The model
cache, token Secret, environment variables, and file bundling sit under **Additional options**,
closed by default, which lists its sections and counts changed ones. Scale, variables, model cache,
and environment variables collapse to a one-line summary. Environment variables, and scale tables
with more than four components, start collapsed.

`ExampleSelector` wraps its bundles in `DeploymentCustomizerProvider`, so model, image, storage,
and Secret choices, and which sections are open, carry across the bundles on a page; replicas,
environment variables, and names stay per manifest. Outside `ExampleSelector`, wrap a YAML embed
directly; other content inside the wrapper renders as written:

```mdx
import { DeploymentCustomizer } from "@/components/DeploymentCustomizer";

<DeploymentCustomizer>

[Source: `agg.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/agg.yaml)

<Code src="../../../../../examples/backends/vllm/deploy/agg.yaml" title="agg.yaml" language="yaml" maxLines={0} />

</DeploymentCustomizer>
```

`deployment-customizer.ts` holds the manifest engine: the YAML line model, analysis, the
transform, generated files, highlighting, and the line diff. Keep it import-free:
`docs/tests/test_deployment_customizer.py` runs it with Node against every embedded manifest and
checks the results with PyYAML. `deployment-customizer-data.ts` holds the model suggestions and
derives image tags and published repositories from `releases.data.ts`. Styles live in
`DeploymentCustomizerStyles.tsx`.
