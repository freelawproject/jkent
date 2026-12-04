"""Generative form-submission conformance rig.

Generates HTML forms + fill plans with Hypothesis, then fans a single
submission across every transport (HTTP, Playwright/chromium,
Camoufox/firefox) and checks that each reaches the server identically to a
browser oracle.

The oracle is a plain browser only as far as a browser has an answer. A form
submitted as rendered, or with edits a user could make by hand (typing,
checking a box, picking an existing option), is checked against a plain
browser submitting that same form. The rest of ``data=`` (fields with no
control, a positional list shorter or longer than its cluster, a value no
``<option>`` or box carries) has no browser-native answer, so the oracle page
is built by the rig's own implementation of ``Form.submit``'s documented
override rules (controls a short list does not reach are dropped, a missing
``<option>`` is added, surplus values are appended at the form's end) and a
browser submits that. For those cases the rig checks that every transport
implements the rules identically, not that the rules themselves are right.

See ``tests/driver/unified/test_form_transport_conformance.py`` for the
``@given`` bindings and ``harness.py`` for the per-example execution.
"""
