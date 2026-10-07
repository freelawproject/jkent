# Get past an interstitial

<!-- STUB — not yet written.
     Lands with: feat(unified_driver): add interstitial handlers
     Sources: jkent/driver/unified_driver/interstitials.py
     Delete this comment when the page has real content. -->

Configure the handlers for challenge pages, consent walls and redirect gates.

## Planned contents

- Which interstitials are handled out of the box
- `CFCAP_HANDLER` runs headed and needs an X display (Xvfb in the
  container) plus `xdotool`: its default is headed, and a headless passed
  to `RunBootstrapper` / `build_transport` or set by the camoufox profile
  raises `ScraperConfigError` before the browser launches.
  `RCAP_HANDLER` runs headless.
- Enabling and ordering handlers
- What a handler failure looks like in the db
- When the answer is a different transport
