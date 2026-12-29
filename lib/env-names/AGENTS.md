# lib/env-names

`dynamo-env-names` is the registry of the environment variables that configure Dynamo: one string constant per variable, grouped by area, with its documentation. `dynamo-runtime` re-exports it as `dynamo_runtime::config::environment_names`.

## Rules

- **No dependencies.** A crate names a variable here without linking `dynamo-runtime`. Code that reads or parses a variable belongs with its caller (`dynamo-truthy` parses booleans).
- **One definition per variable.** Add a new variable here, with a doc comment, and list it in `test_no_duplicate_env_var_names`. Do not repeat the string in another crate; import the constant.
- **A name is a user contract.** Renaming a variable breaks deployments. Keep the old name readable for the deprecation window and document the change on the docs site's deprecations page.
- The user-facing reference is `docs/fern/pages/reference/general/environment-variables.mdx`, generated from this crate by `docs/fern/scripts/gen_env_reference.py`; rerun it when a variable is added or changed (CI fails on a stale page). Observability guidance lives in `docs/fern/pages/reference/observability/environment-variables.mdx`.

## Test

```bash
cargo test -p dynamo-env-names
```
