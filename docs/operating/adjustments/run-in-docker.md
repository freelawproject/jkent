# Run in Docker

<!-- STUB — not yet written.
     Lands with: feat(deploy): add run script and docker image
     Sources: docker/Dockerfile, docker/compose.yaml, docker/entrypoint.sh, jkent/driver/xvfb.py
     Delete this comment when the page has real content. -->

Use the image and compose file in the repo's `docker/` directory. Neither is
part of the installed package; both work from a jkent checkout.

## Planned contents

- Building the image
- `compose.yaml` and the `runs/` bind mount
- `JKENT_JURISCRAPER_PATH` is required (no sibling-checkout default),
  exported or in `docker/.env`
- `entrypoint.sh` and the Xvfb display (what `CFCAP_HANDLER` scrapers,
  which always run headed, launch onto)
- Passing a scraper and its parameters
- Extending the image from a downstream overlay compose file: extra mounts
  under `/work` and `JKENT_EXTRA_EDITABLES`
