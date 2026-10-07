# Declare driver requirements

<!-- STUB — not yet written.
     Lands with: feat(unified_driver): add rate limiters and driver requirements
     Sources: jkent/driver/unified_driver/requirements.py
     Delete this comment when the page has real content. -->

Tell the driver what the scraper needs — a browser, a display, a specific engine.

## Planned contents

- `DriverRequirement` values and what each one selects
- Requiring a browser, and the cost of doing so
- Requiring a headed browser: `CFCAP_HANDLER` runs headed, on a display
  (Xvfb in the container); a headless setting for it is a config error
- How the bootstrapper resolves the set
