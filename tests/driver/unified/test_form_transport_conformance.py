"""Generative form-submission conformance across every transport.

Hypothesis generates HTML forms + fill plans; each example is submitted through
the HTTP transport, the chromium Playwright transport and, under
``pytest --camoufox``, the camoufox/firefox transport, and compared against a
browser oracle (raw Playwright chromium, no jkent form code in the path).
A form submitted as rendered, or with edits a user could make by hand, is
checked against that browser submitting the same form. ``data=`` overrides
with no browser-native answer (extra fields, ragged positional lists, a
value no ``<option>`` or box carries) are checked against a page the rig
builds from its own implementation of the documented override rules, which
the browser then submits: those probes show every transport implements the
rules identically, not that the rules are right.

A baseline plus isolated probes, each pinning a single behaviour (so a
failure attributes cleanly):

* :func:`test_happy_path_matches_browser` — POST forms of input/button controls.
  Order-sensitive: every transport reconstructs a browser-identical submission
  (values, repeated keys, and order).
* :func:`test_extra_fields_reach_server` — fields added via
  ``Form.submit(data=)`` with no rendered control (the Playwright fill path
  injects a hidden input for them).
* :func:`test_field_order_matches_browser` — submitted-field document order
  across control types (``find_form`` collects controls in one document-order
  pass).
* :func:`test_disabled_fields_not_submitted` — disabled controls (``find_form``
  skips them).
* :func:`test_disabled_fieldset_matches_browser` — controls in a
  ``<fieldset disabled>`` submit nothing, but for its first ``<legend>``'s.
* :func:`test_hidden_form_matches_browser` — a ``display:none`` form, in the
  DOM but never visible.
* :func:`test_multiple_submit_buttons` — only the activated submit button's
  name/value is submitted (``Form.submit`` emits the submit control matched by
  ``submit_selector``).
* :func:`test_link_submitter_matches_browser` — a ``submit_selector``
  naming a link sends no submit control's pair.
* :func:`test_default_submitter_matches_browser` — with no
  ``submit_selector``, the first submit control in document order submits,
  even an unnamed one.
* :func:`test_buttonless_form_matches_browser` — a form with no submit
  control still submits, with no button pair.
* :func:`test_postback_matches_browser` — an ``__EVENTTARGET`` postback
  sends no submit control's pair, though the form has some.
* :func:`test_repeated_get_params_match_browser` — a key submitted more than
  once on a GET form (the queue folds GET params with
  ``urlencode(..., doseq=True)``, so repeated keys repeat).
* :func:`test_duplicate_names_match_browser` — a key repeated by several
  *distinct* controls sharing one name (not a checkbox group / multi-select).
  Order-sensitive: ``find_form`` must accumulate every same-named control and
  the repeats must survive POST body encoding in document order.
* :func:`test_duplicate_fill_matches_browser` — overriding *some* of those
  same-named controls via a positional ``data={name: [...]}`` list, with
  ``None`` entries keeping a control's rendered default. Exercises the
  repeated-field fill path and ``Form.submit``'s ``None`` resolution.
* :func:`test_ragged_fill_matches_browser` — the same positional list, but
  longer or shorter than the cluster it addresses: a surplus value still
  reaches the server, and a control the list never reaches submits nothing.
* :func:`test_shared_name_scalar_matches_browser` — a single (non-list)
  override for a name several controls share submits that name once.
* :func:`test_repeated_selects_match_browser` — several same-named single
  ``<select>`` elements filled positionally from one list (a list value is a
  repeated key, not a ``<select multiple>``).
* :func:`test_group_overrides_match_browser` — radio/checkbox groups
  overridden via ``data=``: the browser transports uncheck what the override
  dropped and inject a hidden input for a value no box carries.
  Order-sensitive: a checked box submits where it sits.
* :func:`test_duplicate_value_groups_match_browser` — a checkbox group
  whose boxes share a value: each value checks one box, in document order.
* :func:`test_select_overrides_match_browser` — ``<select>`` overrides via
  ``data=``: the browser transports select exactly the override, injecting
  an ``<option>`` for a value no option carries. Order-sensitive: the
  values submit at the select, in option order.
* :func:`test_split_groups_match_browser` — a radio/checkbox group split
  by other fields: each value submits at its box.
* :func:`test_split_selects_match_browser` — same-named ``<select
  multiple>`` elements split by other fields: each submits its own share.
* :func:`test_deferred_overrides_match_browser` — overrides passed as
  resolvers: a result lands where the value itself would, a blank
  ``__EVENTTARGET`` included.
* :func:`test_wild_names_match_browser` — field names carrying quotes,
  backslashes and brackets, which the fill path looks controls up by.

Everything runs on one persistent loop with the transports opened once
(:mod:`tests.form_conformance.harness`); the module skips when chromium cannot
launch (no oracle => no ground truth).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from hypothesis import example, given, settings
from icontract import ViolationError

from jkent.driver.database_engine import queue as queue_module
from tests.form_conformance import harness as harness_module
from tests.form_conformance import strategies as strat
from tests.form_conformance.echo_server import Canonical, diff_message
from tests.form_conformance.harness import Harness
from tests.form_conformance.model import (
    CHECKBOXES,
    LINK,
    MULTISELECT,
    RADIOS,
    SUBMIT,
    TEXT,
    Control,
    Fieldset,
    FormCase,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

# Camoufox can only launch one Firefox at a time; under --camoufox, share
# test_camoufox_transport's xdist group so the two never launch concurrently.
pytestmark = [pytest.mark.generative, pytest.mark.xdist_group("camoufox")]

# Browsers are slow; keep the per-test budget bounded regardless of profile.
_SETTINGS = settings(max_examples=30, deadline=None)


@pytest.fixture(scope="module")
def harness(
    request: pytest.FixtureRequest, browser_launch_failure: str | None
) -> Iterator[Harness]:
    """Open the echo server, DB, transports and oracle once for the module.

    Gated on chromium, which the oracle runs on. The camoufox transport
    joins only under ``--camoufox``, like every other camoufox test. Past
    the gate every transport opened and the oracle stay required, so a
    launch failure inside ``open`` fails the rig instead of degrading it.
    """
    # Module-scoped, so it can't take the function-scoped require_browser.
    if browser_launch_failure is not None:
        pytest.skip(f"no launchable browser engine: {browser_launch_failure}")
    loop = asyncio.new_event_loop()
    h = Harness(loop, camoufox=request.config.getoption("camoufox"))
    try:
        loop.run_until_complete(h.open())
        yield h
    finally:
        loop.run_until_complete(h.aclose())
        loop.close()


def _key(value: Canonical | str, *, ordered: bool) -> object:
    """Comparable projection: ordered pairs, or a multiset of pairs.

    The method and content type always take part.
    """
    if isinstance(value, str):  # error marker: a str never equals a tuple
        return value
    method, content_type, pairs = value
    if ordered:
        return (method, content_type, pairs)
    return (method, content_type, frozenset(Counter(pairs).items()))


def _unclicked(oracle: Canonical, names: tuple[str, ...]) -> Canonical:
    """``oracle`` with an image submitter's click coordinates zeroed.

    The oracle clicks, and a click sends where the image was hit; every
    transport sends ``0``/``0`` (``requestSubmit`` has no click point). So
    against the oracle only the coordinate *names* are compared, while the
    transports' values must still agree with each other.
    """
    method, content_type, pairs = oracle
    return (
        method,
        content_type,
        tuple((n, "0" if n in names else v) for n, v in pairs),
    )


def _check(harness: Harness, case: FormCase, *, ordered: bool) -> None:
    """Drive one case and assert every live transport matches the oracle."""
    oracle, results = harness.loop.run_until_complete(harness.run_case(case))
    oracle = _unclicked(oracle, case.coordinate_names)
    target = _key(oracle, ordered=ordered)
    mismatched = [
        (n, r) for n, r in results if _key(r, ordered=ordered) != target
    ]
    if mismatched:
        raise AssertionError(diff_message(f"case: {case!r}", oracle, results))


# An image button as the submitter: a browser sends ``s0.x``/``s0.y`` at its
# position, never ``s0=go``.
_IMAGE_SUBMIT = FormCase(
    method="POST",
    controls=(
        Control(kind=TEXT, name="n0", elem_id="c0", value="a"),
        Control(
            kind=SUBMIT,
            name="s0",
            elem_id="c1",
            label="go",
            activated=True,
            submit_as_image=True,
        ),
        Control(kind=TEXT, name="n2", elem_id="c2", value="b"),
    ),
)


@given(case=strat.happy_cases())
@example(case=_IMAGE_SUBMIT)
@_SETTINGS
def test_happy_path_matches_browser(harness: Harness, case: FormCase) -> None:
    """Input/button POST forms reach the server identically to a browser."""
    _check(harness, case, ordered=True)


@given(case=strat.cross_type_cases())
@_SETTINGS
def test_field_order_matches_browser(harness: Harness, case: FormCase) -> None:
    """Submitted fields should be in document order, as a browser sends them.

    find_form collects all controls in one document-order pass, so a
    ``<select>``/``<textarea>`` among inputs keeps its position.
    """
    _check(harness, case, ordered=True)


@given(case=strat.get_multivalue_cases())
@_SETTINGS
def test_repeated_get_params_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """A key submitted multiple times on a GET form must repeat, as in a browser.

    The queue folds GET params with
    ``urlencode(..., doseq=True)``, so a checkbox group / multi-select encodes
    as repeated names (``q=a&q=b``) rather than one repr of the list.
    """
    _check(harness, case, ordered=False)


# A repeated key split by a distinct one (``d0=a, n1=x, d0=b``): the minimal
# shape of the regression where ``Form.submit`` hoisted the second ``d0`` up
# to the first, posting ``d0=a&d0=b&n1=x``.
_SPLIT_CLUSTER = FormCase(
    method="POST",
    controls=(
        Control(kind=TEXT, name="d0", elem_id="c0", value="a"),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(kind=TEXT, name="d0", elem_id="c2", value="b"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c3", label="go", activated=True
        ),
    ),
)


@given(case=strat.duplicate_name_cases())
@example(case=_SPLIT_CLUSTER)
@_SETTINGS
def test_duplicate_names_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """Several distinct controls sharing one name submit like a browser.

    Independent ``<input>``/``<textarea>`` elements that share a ``name`` repeat
    that key once per element, in document order — distinct from a checkbox
    group / multi-select (one control, many values). ``find_form`` must collect
    every same-named control (in its one document-order pass) and the
    repeats must survive POST body encoding intact.
    """
    _check(harness, case, ordered=True)


@given(case=strat.duplicate_fill_cases())
@example(case=replace(_SPLIT_CLUSTER, list_overrides=(("d0", ("y", None)),)))
@_SETTINGS
def test_duplicate_fill_matches_browser(
    harness: Harness, case: FormCase
) -> None:
    """Positionally overriding some of several same-named controls matches.

    ``Form.submit(data={name: [...]})`` fills repeated same-named controls in
    order; a ``None`` entry keeps that control's rendered default. The HTTP
    transport must encode the resolved repeats and the Playwright fill path must
    type each override into the matching control — both identical to a browser.
    """
    _check(harness, case, ordered=True)


# A surplus value with a distinct control after its cluster: the browser
# transports append it at the form's end (a hidden input), so ``Form.submit``
# must too, not right after the cluster's last control.
_SURPLUS_BEFORE_UNIQUE = FormCase(
    method="POST",
    controls=(
        Control(kind=TEXT, name="d0", elem_id="c0", value="a"),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c2", label="go", activated=True
        ),
    ),
    list_overrides=(("d0", ("p", "q")),),
)


@given(case=strat.ragged_fill_cases())
@example(case=_SURPLUS_BEFORE_UNIQUE)
# A surplus value and an extra together: the extra's name has no control,
# so it goes after the surplus value of a rendered name.
@example(case=replace(_SURPLUS_BEFORE_UNIQUE, extras=(("x0", "z"),)))
@_SETTINGS
def test_ragged_fill_matches_browser(harness: Harness, case: FormCase) -> None:
    """A positional list longer or shorter than its cluster still matches.

    ``field_data`` is the whole submission for that name, so both ends must
    hold: a value past the last same-named control is submitted all the same
    (the fill path appends a hidden input for it), and a control the list
    never reaches submits nothing (the fill path disables it — leaving it
    filled would post a repeat the HTTP transport does not). Order-sensitive:
    a surplus value lands at the end of the form, everywhere.
    """
    _check(harness, case, ordered=True)


@given(case=strat.shared_scalar_cases())
@_SETTINGS
def test_shared_name_scalar_matches_browser(
    harness: Harness, case: FormCase
) -> None:
    """A scalar override for a shared name submits that name exactly once.

    ``Form.submit`` replaces the cluster's defaults with the one value, and
    the HTTP transport posts it once. Setting only the first same-named
    control would leave the others rendered and submitting; the fill path
    must disable them, as it does for a list shorter than its cluster.
    """
    _check(harness, case, ordered=True)


@given(case=strat.repeated_select_cases())
@_SETTINGS
def test_repeated_selects_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """Same-named single ``<select>`` elements take one value each.

    A list value means a repeated key, not a ``<select multiple>``: the fill
    path must walk the cluster positionally. Handing the whole list to one
    non-multiple select raises a bare ``PlaywrightError`` that
    ``execute_via_navigation`` does not map to a transient, so the request
    would fail permanently with its retry budget untouched. Ragged lists
    behave as in :func:`test_ragged_fill_matches_browser`, order included,
    and a value no option carries must be injected as an ``<option>``.
    """
    _check(harness, case, ordered=True)


# A checkbox group with an unchecked box, then another field: the box's
# value is submitted where the box sits, not after the form's last field.
_GROUP_BEFORE_TEXT = FormCase(
    method="POST",
    controls=(
        Control(
            kind=CHECKBOXES,
            name="n0",
            elem_id="c0",
            options=("a", "b"),
            chosen=("a",),
        ),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c2", label="go", activated=True
        ),
    ),
    group_overrides=(("n0", ("a", "b")),),
)


@given(case=strat.group_override_cases())
@example(case=_GROUP_BEFORE_TEXT)
# Checked boxes submit in document order, whatever order the override has.
@example(
    case=replace(
        _GROUP_BEFORE_TEXT,
        controls=(
            replace(_GROUP_BEFORE_TEXT.controls[0], chosen=()),
            *_GROUP_BEFORE_TEXT.controls[1:],
        ),
        group_overrides=(("n0", ("b", "a")),),
    )
)
@_SETTINGS
def test_group_overrides_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """A radio/checkbox group submits exactly its ``data=`` override.

    ``Form.submit`` puts the override in ``field_data``, which the HTTP
    transport posts verbatim; the Playwright fill path must set the group to
    those values — unchecking rendered boxes the override left out — and
    send any value no box carries as a hidden input. Order-sensitive: a
    checked box submits where it sits, in document order, and only a value
    no box carries goes after the rendered fields.
    """
    _check(harness, case, ordered=True)


# Two boxes carrying ``a`` around one carrying ``b``: one ``a`` checks the
# first ``a`` box only.
_TWIN_BOXES = FormCase(
    method="POST",
    controls=(
        Control(
            kind=CHECKBOXES,
            name="n0",
            elem_id="c0",
            options=("a", "b", "a"),
            chosen=("a",),
        ),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c2", label="go", activated=True
        ),
    ),
    group_overrides=(("n0", ("a",)),),
)


@given(case=strat.duplicate_value_group_cases())
@example(case=_TWIN_BOXES)
# Three ``a`` for two boxes: both checked, the third a hidden input.
@example(case=replace(_TWIN_BOXES, group_overrides=(("n0", ("a", "a", "a")),)))
@_SETTINGS
def test_duplicate_value_groups_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """Each value checks one box, in document order.

    In a group whose boxes share a value, ``Form.submit`` checks the first
    box carrying a value not yet taken, once per time the value is given,
    and the browser fill path must check the same boxes. Order-sensitive:
    a checked box submits where it sits.
    """
    _check(harness, case, ordered=True)


# A multi-select with one option selected, then another field: the
# override's values are all submitted at the select.
_MULTISELECT_BEFORE_TEXT = FormCase(
    method="POST",
    controls=(
        Control(
            kind=MULTISELECT,
            name="n0",
            elem_id="c0",
            options=("a", "b"),
            chosen=("a",),
        ),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c2", label="go", activated=True
        ),
    ),
    select_overrides=(("n0", ("a", "b")),),
)


@given(case=strat.select_override_cases())
@example(case=_MULTISELECT_BEFORE_TEXT)
# Nothing selected: the select still has its position.
@example(
    case=replace(
        _MULTISELECT_BEFORE_TEXT,
        controls=(
            replace(_MULTISELECT_BEFORE_TEXT.controls[0], chosen=()),
            *_MULTISELECT_BEFORE_TEXT.controls[1:],
        ),
        select_overrides=(("n0", ("b", "z", "a")),),
    )
)
@_SETTINGS
def test_select_overrides_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """A ``<select>`` override submits exactly its values, like a browser.

    ``Form.submit`` puts the override in ``field_data`` and the HTTP
    transport posts it, whether or not an option carries each value. The
    Playwright fill path must select exactly those options, injecting an
    ``<option>`` for a value the select lacks — the oracle's form has that
    option rendered. Order-sensitive: the values submit at the select, in
    option order.
    """
    _check(harness, case, ordered=True)


@given(case=strat.wild_name_cases())
@_SETTINGS
def test_wild_names_match_browser(harness: Harness, case: FormCase) -> None:
    """A field name carrying quotes, backslashes or brackets submits intact.

    The HTTP transport posts names as data, so whatever they contain reaches
    the server. The Playwright fill path finds a name's controls with a
    ``[name="…"]`` selector, which a raw ``"`` or ``\\`` would end or
    escape early: the lookup then misses the control or fails outright.
    Unordered, as the case kinds drawn from include the unordered ones.
    """
    _check(harness, case, ordered=False)


@given(case=strat.disabled_cases())
@_SETTINGS
def test_disabled_fields_not_submitted(
    harness: Harness, case: FormCase
) -> None:
    """Disabled controls must not be submitted by any transport.

    find_form skips disabled controls, so neither the HTTP
    transport submits them nor the Playwright fill path tries to type into them.
    """
    _check(harness, case, ordered=False)


# A name shared by a control the fieldset disables and one it does not: a
# positional override's one value goes to the enabled control.
_FIELDSET_SHARED_NAME = FormCase(
    method="POST",
    controls=(
        Control(kind=TEXT, name="n0", elem_id="c0", value="x"),
        Control(kind=TEXT, name="d0", elem_id="c1", value="a"),
        Control(kind=TEXT, name="d0", elem_id="c2", value="b"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c3", label="go", activated=True
        ),
    ),
    fieldset=Fieldset(legend=("c0",), body=("c1",)),
    list_overrides=(("d0", ("p",)),),
)

# A submit control the fieldset disables, first in the form: the default
# submitter is the enabled one after it.
_FIELDSET_DEFAULT_SUBMITTER = FormCase(
    method="POST",
    controls=(
        Control(kind=SUBMIT, name="fs", elem_id="c0", label="no"),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=SUBMIT, name="s0", elem_id="c2", label="go", activated=True
        ),
    ),
    fieldset=Fieldset(body=("c0",)),
    explicit_submitter=False,
)


@given(case=strat.fieldset_cases())
@example(case=_FIELDSET_SHARED_NAME)
@example(case=_FIELDSET_DEFAULT_SUBMITTER)
@_SETTINGS
def test_disabled_fieldset_matches_browser(
    harness: Harness, case: FormCase
) -> None:
    """A ``<fieldset disabled>`` disables what it holds, as in a browser.

    No control it disables submits, a submit control among them included,
    so the default submitter is the first one it leaves enabled. A control
    in its first ``<legend>`` is exempt and submits as usual.
    """
    _check(harness, case, ordered=True)


@given(case=strat.hidden_form_cases())
@_SETTINGS
def test_hidden_form_matches_browser(harness: Harness, case: FormCase) -> None:
    """A form that is in the DOM but not visible still submits.

    A ``display:none`` postback/download form is posted by the HTTP
    transport like any other, so the browser transports must wait for it to
    be attached, not visible: waiting for visibility times out every attempt.
    """
    _check(harness, case, ordered=True)


@given(case=strat.extra_cases())
@_SETTINGS
def test_extra_fields_reach_server(harness: Harness, case: FormCase) -> None:
    """Fields added via ``Form.submit(data=)`` reach the server everywhere.

    The Playwright fill path injects a hidden input for any
    ``field_data`` name with no rendered control, so the browser transports
    submit extra fields just as the HTTP transport does.
    """
    _check(harness, case, ordered=False)


@given(case=strat.multi_submit_cases())
@_SETTINGS
def test_multiple_submit_buttons(harness: Harness, case: FormCase) -> None:
    """Only the activated submit button's name/value should be submitted.

    Form.submit emits only the submit control matched by an ``#id``
    ``submit_selector`` (or the first, for implicit submission), so
    activating a non-first button does not leak the first button's pair.
    """
    _check(harness, case, ordered=False)


# A LinkButton after a named submit button: the button must not go.
_LINK_AFTER_BUTTON = FormCase(
    method="POST",
    controls=(
        Control(kind=TEXT, name="n0", elem_id="c0", value="a"),
        Control(kind=SUBMIT, name="btn", elem_id="c1", label="go"),
        Control(
            kind=LINK, name="", elem_id="c2", label="next", activated=True
        ),
    ),
)


@given(case=strat.link_submitter_cases())
@example(case=_LINK_AFTER_BUTTON)
@_SETTINGS
def test_link_submitter_matches_browser(
    harness: Harness, case: FormCase
) -> None:
    """A ``submit_selector`` naming a link sends no submit control's pair.

    The browser transports submit the link's form with no submitter, as
    the link's own click handler does. ``Form.submit`` must not stand the
    form's first submit button in for it.
    """
    _check(harness, case, ordered=True)


# An unnamed submit button before a named one, no ``submit_selector``: the
# browser activates the unnamed one and sends no button pair, so ``btn=go``
# must not go either.
_UNNAMED_FIRST = FormCase(
    method="POST",
    controls=(
        Control(kind=TEXT, name="n0", elem_id="c0", value="a"),
        Control(
            kind=SUBMIT,
            name="",
            elem_id="c1",
            label="first",
            activated=True,
            submit_typeless=True,
        ),
        Control(kind=SUBMIT, name="btn", elem_id="c2", label="go"),
    ),
    explicit_submitter=False,
)


@given(case=strat.default_submitter_cases())
@example(case=_UNNAMED_FIRST)
@_SETTINGS
def test_default_submitter_matches_browser(
    harness: Harness, case: FormCase
) -> None:
    """Without a ``submit_selector`` the first submit control submits.

    Named or not: implicit submission takes the first in document order,
    which is what the browser transports' default submitter picks. An
    unnamed one sends no pair, so ``Form.submit`` must not fall back to the
    first *named* one.
    """
    _check(harness, case, ordered=True)


@given(case=strat.buttonless_cases())
@example(
    case=FormCase(
        method="POST",
        controls=(Control(kind=TEXT, name="n0", elem_id="c0", value="a"),),
        explicit_submitter=False,
    )
)
@_SETTINGS
def test_buttonless_form_matches_browser(
    harness: Harness, case: FormCase
) -> None:
    """A form with no submit control submits its fields alone.

    The HTTP transport posts them with no button pair; the browser
    transports have no submitter to find, so they submit the form itself.
    """
    _check(harness, case, ordered=True)


# A postback from a form whose first control is a named submit button.
_POSTBACK = FormCase(
    method="POST",
    controls=(
        Control(kind=SUBMIT, name="btn", elem_id="c0", label="go"),
        Control(kind=TEXT, name="__EVENTTARGET", elem_id="c1"),
        Control(kind=TEXT, name="n2", elem_id="c2", value="a"),
    ),
    scalar_overrides=(("__EVENTTARGET", "grid"),),
    explicit_submitter=False,
    postback=True,
)


@given(case=strat.postback_cases())
@example(case=_POSTBACK)
@_SETTINGS
def test_postback_matches_browser(harness: Harness, case: FormCase) -> None:
    """An ``__EVENTTARGET`` postback sends no submit control's pair.

    The browser transports fire it as ``__doPostBack`` does, with a bare
    ``form.submit()``; ``Form.submit`` must leave every button out too, or
    an ASP.NET server takes the button for the event and ignores
    ``__EVENTTARGET``.
    """
    _check(harness, case, ordered=True)


# An unchecked radio, a field, then the checked radio of the same group:
# overridden with the value it already submits, the group is left alone.
_SPLIT_RADIOS = FormCase(
    method="POST",
    controls=(
        Control(kind=RADIOS, name="n0", elem_id="c0", options=("a",)),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=RADIOS, name="n0", elem_id="c2", options=("b",), chosen=("b",)
        ),
        Control(
            kind=SUBMIT, name="s0", elem_id="c3", label="go", activated=True
        ),
    ),
    group_overrides=(("n0", "b"),),
)


@given(case=strat.split_group_cases())
@example(case=_SPLIT_RADIOS)
@_SETTINGS
def test_split_groups_match_browser(harness: Harness, case: FormCase) -> None:
    """A group split by other fields submits each value at its box.

    Order-sensitive: a value is submitted on whichever side of the fields
    between its box sits.
    """
    _check(harness, case, ordered=True)


# Two ``<select multiple>`` sharing a name, a field between them, overridden
# with what they render.
_SPLIT_SELECTS = FormCase(
    method="POST",
    controls=(
        Control(
            kind=MULTISELECT,
            name="n0",
            elem_id="c0",
            options=("a",),
            chosen=("a",),
        ),
        Control(kind=TEXT, name="n1", elem_id="c1", value="x"),
        Control(
            kind=MULTISELECT,
            name="n0",
            elem_id="c2",
            options=("b",),
            chosen=("b",),
        ),
        Control(
            kind=SUBMIT, name="s0", elem_id="c3", label="go", activated=True
        ),
    ),
    select_overrides=(("n0", ("a", "b")),),
)


@given(case=strat.split_select_cases())
@example(case=_SPLIT_SELECTS)
# Both values moved to the other select.
@example(
    case=replace(
        _SPLIT_SELECTS,
        controls=(
            replace(_SPLIT_SELECTS.controls[0], options=("a", "b")),
            *_SPLIT_SELECTS.controls[1:],
        ),
        select_overrides=(("n0", ("b", "z")),),
    )
)
@_SETTINGS
def test_split_selects_match_browser(harness: Harness, case: FormCase) -> None:
    """Same-named ``<select multiple>`` each submit the values they take.

    Each takes the override's values its options carry that an earlier one
    has not, and the first takes what none carries. Order-sensitive: a
    select's values are submitted where it sits.
    """
    _check(harness, case, ordered=True)


@given(case=strat.deferred_cases())
@example(case=replace(_SPLIT_RADIOS, deferred=True))
@example(case=replace(_SPLIT_SELECTS, deferred=True))
@example(
    case=replace(
        _POSTBACK,
        controls=(
            replace(_POSTBACK.controls[0], activated=True),
            *_POSTBACK.controls[1:],
        ),
        scalar_overrides=(("__EVENTTARGET", ""),),
        postback=False,
        deferred=True,
    )
)
@_SETTINGS
def test_deferred_overrides_match_browser(
    harness: Harness, case: FormCase
) -> None:
    """An override a resolver returns submits as the value itself does.

    ``Form.submit`` cannot tell which box, option or submit control a
    resolver's value takes until it is resolved. Order-sensitive.
    """
    _check(harness, case, ordered=True)


# --- the rig's own faults -------------------------------------------------
#
# A divergence is a transport answering differently from the oracle. A fault
# in the rig's own staging is not one, and must not be reported as one: it
# would read as a transport bug (and, under the unordered comparison, as a
# transport that returned nothing), pointing the reader at the wrong code.


def _drain(harness: Harness) -> None:
    """Dequeue every pending row a faulted staging left behind.

    The module's harness is shared: staging asserts that exactly one row is
    pending, so a leftover would fail every later case.
    """
    queue = harness.queue
    assert queue is not None

    async def drain() -> None:
        while await queue.get_next_request() is not None:
            queue.request_done()

    harness.loop.run_until_complete(drain())


def test_a_staging_fault_raises_rather_than_diverging(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault staging the parent form is the rig's, raised as itself."""

    async def broken(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("staging fault")

    monkeypatch.setattr(harness_module, "insert_staged_parent", broken)
    with pytest.raises(AssertionError, match="staging fault"):
        harness.loop.run_until_complete(harness.run_case(_SPLIT_CLUSTER))


def test_a_missed_dequeue_reports_the_miss(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staged row that is not dequeued fails on that, not on its release.

    Releasing a claim that was never taken is its own contract violation;
    raised first, it would hide what actually went wrong.
    """
    queue = harness.queue
    assert queue is not None

    async def nothing() -> None:
        return None

    monkeypatch.setattr(queue, "get_next_request", nothing)
    try:
        with pytest.raises(AssertionError, match="was not dequeued"):
            harness.loop.run_until_complete(harness.run_case(_SPLIT_CLUSTER))
    finally:
        monkeypatch.undo()
        _drain(harness)


def test_staging_checks_the_queue_round_trip(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staging goes through the queue's insert funnel and its postcondition.

    ``RequestQueue._insert_payload`` ensures every row deserializes and
    re-serializes to itself; a staging path of its own would skip that.
    """

    def never(*_args: object) -> bool:
        return False

    monkeypatch.setattr(queue_module, "_row_round_trips", never)
    with pytest.raises(ViolationError, match="re-serializes to itself"):
        harness.loop.run_until_complete(harness.run_case(_SPLIT_CLUSTER))
