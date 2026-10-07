# Scripts and entry points

<!-- STUB — not yet written.
     Lands with: feat(deploy): add run script and docker image
     Sources: scripts/run_unified.py, docker/entrypoint.sh
     Delete this comment when the page has real content. -->

`scripts/run_unified.py` and the container entrypoint.

`scripts/run_unified.py` is a local-development script: it lives in the jkent
repo and is not installed with the package, so run it from a checkout
(`uv run python scripts/run_unified.py ...`).

## Planned contents

- Arguments and defaults
- Exit codes
- Environment the entrypoint sets up
