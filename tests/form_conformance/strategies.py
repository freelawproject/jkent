"""Hypothesis strategies producing :class:`FormCase` variants.

Each entry point isolates one comparison dimension so a failure attributes to a
single behaviour:

* :func:`happy_cases` — POST forms built only from input/button controls
  (``find_form`` preserves their document order) with single-valued or
  repeated-key (checkbox/radio) fields, submitted with or without a
  ``submit_selector``. The well-behaved baseline: every
  transport is expected to match the browser, order included.
* :func:`cross_type_cases` — forms containing a ``<select>`` or ``<textarea>``
  *before* the input/button controls and the trailing submit button, so any
  cross-type reorder by ``find_form`` is observable. Probed with an
  order-sensitive comparison.
* :func:`get_multivalue_cases` — GET forms with a checkbox group / multi-select
  that submits a key more than once. Probes repeated-key query encoding.
* :func:`disabled_cases` — POST forms with at least one disabled control.
* :func:`fieldset_cases` — POST forms with a ``<fieldset disabled>`` around
  some controls, submit controls among them, and a ``<legend>`` or two.
* :func:`hidden_form_cases` — a ``display:none`` form, which is in the DOM
  but never visible.
* :func:`extra_cases` — POST forms with at least one field added only via
  ``Form.submit(data=)`` (absent from the rendered markup).
* :func:`multi_submit_cases` — POST forms with two or three submit buttons and a
  *non-first* one activated.
* :func:`buttonless_cases` — POST forms with no submit control at all,
  submitted with no ``submit_selector``.
* :func:`link_submitter_cases` — POST forms submitted through a link (an
  ASP.NET ``LinkButton``) named by ``submit_selector``, submit buttons
  beside it.
* :func:`postback_cases` — ASP.NET postbacks: ``__EVENTTARGET`` set through
  ``data=`` in a form with submit controls, and no ``submit_selector``.
* :func:`default_submitter_cases` — POST forms with two or three submit
  controls, the first unnamed, and no ``submit_selector``: the first in
  document order submits, contributing no pair (or bare ``x``/``y``).
* :func:`duplicate_name_cases` — POST forms where several *distinct* controls
  (text/hidden/textarea) share one ``name``, so a key repeats from independent
  elements rather than from a single checkbox group / multi-select. Probed with
  an order-sensitive comparison.
* :func:`duplicate_fill_cases` — same same-named cluster, but some controls are
  overridden via a positional ``data={name: [...]}`` list (with ``None`` entries
  keeping a control's rendered default). Probes the repeated-field fill path.
* :func:`ragged_fill_cases` — the same cluster with a positional list that is
  *shorter or longer* than it: a surplus value still submits (as a hidden
  input in the browser), and a control the list never reaches submits nothing
  at all. Probes the two ends of the repeated-field fill path.
* :func:`shared_scalar_cases` — the same cluster overridden with a single
  (non-list) value, which the name must submit exactly once.
* :func:`repeated_select_cases` — several same-named single ``<select>``
  elements filled positionally from one list (a list value does not imply
  ``<select multiple>``), the list again possibly ragged.
* :func:`group_override_cases` — POST forms whose radio/checkbox groups are
  overridden via ``data=``: a checkbox subset (empty included) or single
  value, a radio value, and values no box carries. Probes that the group
  submits exactly the override — rendered boxes it left out unchecked.
* :func:`duplicate_value_group_cases` — a checkbox group in which two or
  more boxes carry the same value, as rendered or overridden via ``data=``:
  each value checks one box, in document order.
* :func:`select_override_cases` — POST forms whose ``<select>`` /
  ``<select multiple>`` are overridden via ``data=``, sometimes with a value
  no option carries, which the browser transports must inject.
* :func:`split_group_cases` — a radio/checkbox group split in two by other
  fields, overridden via ``data=``.
* :func:`split_select_cases` — two same-named ``<select multiple>`` with
  other fields between, overridden (sometimes with what they render).
* :func:`blank_postback_cases` — a postback form whose ``__EVENTTARGET`` is
  set blank, which submits with the first submit control.
* :func:`deferred_cases` — overridden cases whose overrides are resolvers.
* :func:`wild_name_cases` — any of the above, with every field name wrapped
  in punctuation a CSS selector treats specially (quotes, backslashes,
  brackets). Probes the browser fill path's lookup of controls by name.

Every strategy draws its markup loosely where a browser is lenient: an
``<input>``'s ``type`` is spelled in any case (``type="Checkbox"``), and a
submit control is a ``<button type=submit>``, an ``<input type=submit>``, a
``<button>`` with no ``type`` at all or an ``<input type=image>``. A
never-filled text control is sometimes ``readonly``: it submits its rendered
value all the same.

Field *names* are synthetic (``n0``, ``s0``, ``x0`` …) everywhere but
:func:`wild_name_cases`, so a failure elsewhere attributes to values and
structure rather than to name escaping. The model HTML-escapes every name it
renders, and the oracle addresses controls by ``#id`` only, so a wild name
needs nothing more on that side. Option/checkbox/radio *values* and submit
labels are selector-safe tokens; text, textarea and extra-field *values* draw
from a wide set (spaces, ``&``, ``=``, ``+``, ``%``, ``<``, unicode) where
encoding fidelity actually matters.
"""

from __future__ import annotations

import string
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypeVar

from hypothesis import strategies as st

from tests.form_conformance.model import (
    CHECKBOXES,
    DISABLED_CHECKBOX,
    DISABLED_TEXT,
    HIDDEN,
    LINK,
    MULTISELECT,
    RADIOS,
    SELECT,
    SUBMIT,
    TEXT,
    TEXTAREA,
    Control,
    Fieldset,
    FormCase,
)

if TYPE_CHECKING:
    from hypothesis.strategies import DrawFn

    from tests.form_conformance.model import Kind, TypeCase

T = TypeVar("T")

# Selector-safe token (option/checkbox/radio values + submit labels).
_TOKEN = st.from_regex(r"[a-zA-Z0-9_-]{1,6}", fullmatch=True)
# Free-form value: spaces, the punctuation where encoding fidelity matters
# (&, =, +, %, <, >, quotes), and any non-ASCII codepoint, astral included.
# Excluded: control characters and line/paragraph separators, which a text
# input strips, and surrogates, which are not text.
_EXCLUDED_CATEGORIES: tuple[Literal["Cc", "Cs", "Zl", "Zp"], ...] = (
    "Cc",
    "Cs",
    "Zl",
    "Zp",
)
_WILD = st.text(
    st.characters(
        min_codepoint=32,
        exclude_categories=_EXCLUDED_CATEGORIES,
    ),
    max_size=8,
)

# Input/button kinds: ``find_form`` keeps these in document order, so they form
# the order-safe baseline. Selects/textareas are added only by cross_type_cases.
_INPUT_KINDS = (TEXT, HIDDEN, CHECKBOXES, RADIOS)
_CROSS_KINDS = (SELECT, MULTISELECT, TEXTAREA)
# Kinds whose single submitted value lives entirely in the rendered markup
# (no fill, no override). Several can share one name and a browser submits each
# value exactly once, in document order — so they can repeat a key from
# *distinct* elements without the Form.submit override dict (keyed by name)
# having to express the repeat.
_DUP_KINDS = (TEXT, HIDDEN, TEXTAREA)
# How a ``type`` attribute is spelled: HTML types are case-insensitive, and
# legacy markup writes ``type="Checkbox"`` / ``type="SUBMIT"``.
_CASES: tuple[TypeCase, ...] = ("lower", "upper", "title")
_TYPE_CASES = st.sampled_from(_CASES)
# How a submit control renders: <button type=submit>, <input type=submit>, a
# <button> with no type at all (a submit button by default), or an
# <input type=image>, which submits click coordinates instead of its value.
_SUBMIT_STYLES = st.sampled_from(("button", "input", "typeless", "image"))


def _tokens(draw: DrawFn, lo: int, hi: int) -> tuple[str, ...]:
    return tuple(draw(st.lists(_TOKEN, min_size=lo, max_size=hi, unique=True)))


def _subset(draw: DrawFn, options: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(o for o in options if draw(st.booleans()))


def _plain_control(draw: DrawFn, kind: Kind, idx: int) -> Control:
    """Build one non-submit control (synthetic name ``n{idx}`` / id ``c{idx}``).

    An ``<input>`` kind spells its ``type`` in a drawn case.
    """
    control = _uncased_control(draw, kind, idx)
    if kind in (TEXT, HIDDEN, CHECKBOXES, RADIOS):
        control = replace(control, type_case=draw(_TYPE_CASES))
    return control


def _uncased_control(draw: DrawFn, kind: Kind, idx: int) -> Control:
    name, elem_id = f"n{idx}", f"c{idx}"
    if kind in (TEXT, TEXTAREA):
        fill = draw(st.booleans())
        return Control(
            kind=kind,
            name=name,
            elem_id=elem_id,
            value=draw(_WILD),
            fill=fill,
            # Every harvested default is replayed, so a read-only control
            # reaches the fill path without any override.
            readonly=not fill and draw(st.booleans()),
        )
    if kind == HIDDEN:
        return Control(
            kind=kind, name=name, elem_id=elem_id, value=draw(_WILD)
        )
    if kind in (SELECT, RADIOS):
        options = _tokens(draw, 1, 4)
        # Single-valued: render zero or one chosen. A single <select> with none
        # chosen still submits its first option (browser + find_form agree).
        chosen = draw(st.sampled_from([(), *[(o,) for o in options]]))
        return Control(
            kind=kind,
            name=name,
            elem_id=elem_id,
            options=options,
            chosen=chosen,
        )
    if kind in (MULTISELECT, CHECKBOXES):
        options = _tokens(draw, 1, 4)
        return Control(
            kind=kind,
            name=name,
            elem_id=elem_id,
            options=options,
            chosen=_subset(draw, options),
        )
    raise AssertionError(f"not a plain kind: {kind}")


def _disabled_control(draw: DrawFn, idx: int) -> Control:
    name, elem_id = f"n{idx}", f"c{idx}"
    if draw(st.booleans()):
        return Control(
            kind=DISABLED_TEXT,
            name=name,
            elem_id=elem_id,
            value=draw(_WILD.filter(bool)),
        )
    return Control(
        kind=DISABLED_CHECKBOX, name=name, elem_id=elem_id, value=draw(_TOKEN)
    )


def _submit(
    idx: int,
    *,
    name: str,
    label: str,
    activated: bool,
    as_input: bool = False,
) -> Control:
    return Control(
        kind=SUBMIT,
        name=name,
        elem_id=f"c{idx}",
        label=label,
        activated=activated,
        submit_as_input=as_input,
    )


def _styled_submit(
    draw: DrawFn, idx: int, *, name: str, activated: bool
) -> Control:
    """A submit control in a drawn markup style and ``type`` spelling."""
    style = draw(_SUBMIT_STYLES)
    return replace(
        _submit(
            idx,
            name=name,
            label=draw(_TOKEN),
            activated=activated,
            as_input=style == "input",
        ),
        submit_typeless=style == "typeless",
        submit_as_image=style == "image",
        type_case=draw(_TYPE_CASES),
    )


def _plain_controls(
    draw: DrawFn, kinds: tuple[Kind, ...], start: int, lo: int, hi: int
) -> tuple[list[Control], int]:
    """Draw ``lo..hi`` plain controls from ``kinds``; return them and next idx."""
    out: list[Control] = []
    idx = start
    for _ in range(draw(st.integers(min_value=lo, max_value=hi))):
        out.append(_plain_control(draw, draw(st.sampled_from(kinds)), idx))
        idx += 1
    return out, idx


def _interleaved(
    draw: DrawFn, cluster: list[Control], start: int
) -> tuple[list[Control], int]:
    """Shuffle ``cluster`` among ``0..3`` uniquely named text/hidden controls.

    The uniquely named controls are drawn from ``start`` on; the result is one
    drawn permutation of both, so a same-named cluster can sit contiguously,
    split by distinct keys, or at either end. Returns it and the next idx.
    """
    uniques, idx = _plain_controls(draw, (TEXT, HIDDEN), start, 0, 3)
    return list(draw(st.permutations([*uniques, *cluster]))), idx


def _single_submit(draw: DrawFn, idx: int) -> Control:
    has_name = draw(st.booleans())
    return _styled_submit(
        draw, idx, name=("s0" if has_name else ""), activated=True
    )


@st.composite
def happy_cases(draw: DrawFn) -> FormCase:
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 4)
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        # The lone submit is the default submitter, so naming it or not
        # must submit the same.
        explicit_submitter=draw(st.booleans()),
    )


@st.composite
def cross_type_cases(draw: DrawFn) -> FormCase:
    # Select/textarea(s) FIRST, then input/button control(s), then a NAMED
    # submit. The submit + inputs sit *after* the cross controls in the
    # document, so any reorder is observable. POST so GET repeated-key encoding
    # can't contaminate the ordering signal; find_form ordering is
    # method-independent.
    controls: list[Control] = []
    idx = 0
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        controls.append(
            _plain_control(draw, draw(st.sampled_from(_CROSS_KINDS)), idx)
        )
        idx += 1
    extra_inputs, idx = _plain_controls(draw, _INPUT_KINDS, idx, 0, 2)
    controls.extend(extra_inputs)
    controls.append(
        _submit(
            idx,
            name="s0",
            label=draw(_TOKEN),
            activated=True,
            as_input=draw(st.booleans()),
        )
    )
    return FormCase(method="POST", controls=tuple(controls))


@st.composite
def get_multivalue_cases(draw: DrawFn) -> FormCase:
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 2)
    # A checkbox group (or multi-select) that submits its key more than once.
    options = _tokens(draw, 2, 4)
    kind = draw(st.sampled_from([CHECKBOXES, MULTISELECT]))
    controls.append(
        Control(
            kind=kind,
            name=f"n{idx}",
            elem_id=f"c{idx}",
            options=options,
            chosen=options,  # all chosen -> repeated key on submit
        )
    )
    idx += 1
    controls.append(_single_submit(draw, idx))
    return FormCase(method="GET", controls=tuple(controls))


@st.composite
def duplicate_name_cases(draw: DrawFn) -> FormCase:
    """Several *distinct* controls that share one ``name``.

    A repeated key produced by independent elements (``<input>`` / ``<input>`` /
    ``<textarea>`` all named ``d0``) rather than by a single checkbox group or
    multi-select. Each duplicate carries its value in the markup — text/hidden
    ``value=``, textarea body — never via a fill/override: ``Form.submit``'s
    ``data=`` dict is keyed by name, so an override would collapse the whole
    accumulated list to one scalar. The airtight-vs-browser intent is therefore
    "submit exactly what the markup says", and a browser submits each such
    control once in document order.

    Order-sensitive: ``find_form`` must accumulate *every* same-named control
    (in its single document-order pass) and the repeated key must survive
    POST body encoding just as a checkbox group's does. Unique-named controls
    are shuffled in among the cluster (:func:`_interleaved`), so a repeated
    key split by distinct ones is checked for order too.
    """
    shared = "d0"
    cluster = [
        Control(
            kind=draw(st.sampled_from(_DUP_KINDS)),
            name=shared,
            elem_id=f"c{idx}",
            value=draw(_WILD),
        )
        for idx in range(draw(st.integers(min_value=2, max_value=4)))
    ]
    controls, idx = _interleaved(draw, cluster, len(cluster))
    controls.append(_single_submit(draw, idx))
    return FormCase(method="POST", controls=tuple(controls))


@st.composite
def duplicate_fill_cases(draw: DrawFn) -> FormCase:
    """Override *some* of several same-named controls via a positional list.

    A cluster of 2..4 fillable controls (text/textarea) share one ``name``. The
    scraper passes ``data={name: [...]}`` where each entry either replaces that
    control's value or is ``None`` to keep its rendered default. Guaranteed to
    draw at least one of each, so both the fill path (``Form.submit`` fills the
    matching control positionally) and the ``None``-keeps-default path are
    exercised every example. A browser submits the cluster in document order
    (overridden values where given, rendered defaults elsewhere); the rig
    asserts every transport matches, order included, with unique-named
    controls shuffled in among the cluster (:func:`_interleaved`).
    """
    shared = "d0"
    count = draw(st.integers(min_value=2, max_value=4))
    cluster = [
        Control(
            kind=draw(st.sampled_from((TEXT, TEXTAREA))),
            name=shared,
            elem_id=f"c{idx}",
            value=draw(_WILD),  # rendered default (kept where override None)
        )
        for idx in range(count)
    ]
    controls, idx = _interleaved(draw, cluster, count)
    values: list[str | None] = []
    for _ in range(count):
        keep_default = draw(st.booleans())
        values.append(None if keep_default else draw(_WILD))
    # Force a mix so each example covers both a positional fill and a kept None.
    if all(v is not None for v in values):
        values[draw(st.integers(0, count - 1))] = None
    if all(v is None for v in values):
        values[draw(st.integers(0, count - 1))] = draw(_WILD)
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        list_overrides=((shared, tuple(values)),),
    )


@st.composite
def ragged_fill_cases(draw: DrawFn) -> FormCase:
    """A positional list that does not line up with its same-named cluster.

    Same shape as :func:`duplicate_fill_cases`, except the ``data={name:
    [...]}`` list is deliberately a different length than the cluster it
    addresses — the two ends of the repeated-field fill path:

    * longer — ``field_data`` carries every repeat and the HTTP transport posts
      them all, so the browser transports must send the surplus too (the fill
      path appends a hidden input per leftover value, as it does for a name
      with no rendered control at all).
    * shorter — ``Form.submit`` replaced the rendered defaults wholesale, so
      the controls the list never reaches must submit *nothing*. Leaving them
      filled would post a repeat the HTTP transport does not; the fill path
      disables them.

    ``None`` entries are drawn too: one past the end of the cluster has no
    default to keep and is dropped by ``_merge_override``, so it contributes no
    surplus. Order-sensitive: a surplus value lands at the end of the form,
    after any control following the cluster, on every side.
    """
    shared = "d0"
    count = draw(st.integers(min_value=1, max_value=3))
    cluster = [
        Control(
            kind=draw(st.sampled_from((TEXT, TEXTAREA))),
            name=shared,
            elem_id=f"c{idx}",
            value=draw(_WILD),  # rendered default (kept where None)
        )
        for idx in range(count)
    ]
    controls, idx = _interleaved(draw, cluster, count)
    # Any length but the cluster's own: that alignment is duplicate_fill_cases.
    size = draw(st.sampled_from([n for n in range(count + 3) if n != count]))
    values = tuple(draw(st.one_of(st.none(), _WILD)) for _ in range(size))
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        list_overrides=((shared, values),),
    )


@st.composite
def shared_scalar_cases(draw: DrawFn) -> FormCase:
    """A single (non-list) override for a name several controls share.

    ``Form.submit`` replaces the cluster's rendered defaults with the one
    value, so the HTTP transport posts the name once. A browser transport
    that sets only the first control and leaves the rest rendered posts the
    others' defaults too. Interleaved, like :func:`duplicate_name_cases`, and
    order-sensitive: the value takes the first control's place.
    """
    shared = "d0"
    cluster = [
        Control(
            kind=draw(st.sampled_from(_DUP_KINDS)),
            name=shared,
            elem_id=f"c{idx}",
            value=draw(_WILD),
        )
        for idx in range(draw(st.integers(min_value=2, max_value=4)))
    ]
    controls, idx = _interleaved(draw, cluster, len(cluster))
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        scalar_overrides=((shared, draw(_WILD)),),
    )


@st.composite
def repeated_select_cases(draw: DrawFn) -> FormCase:
    """Several same-named single ``<select>`` elements filled from one list.

    A list value means "repeated key", not "``<select multiple>``": the fill
    path must hand each same-named select *one* value, positionally. Handing
    the whole list to one non-multiple select raises a bare
    ``PlaywrightError`` that ``execute_via_navigation`` does not map to a
    transient, so the request would fail permanently with its retries
    untouched.

    The list is ragged as often as not (:func:`ragged_fill_cases` covers the
    text controls): a value past the last select submits as a hidden input, a
    select the list never reaches submits nothing. Values are drawn from the
    options the cluster renders *and* from one no option carries, which the
    fill path must inject an ``<option>`` for. Order-sensitive, as
    :func:`ragged_fill_cases` is.
    """
    shared = "d0"
    count = draw(st.integers(min_value=1, max_value=3))
    cluster: list[Control] = []
    for idx in range(count):
        options = _tokens(draw, 1, 3)
        cluster.append(
            Control(
                kind=SELECT,
                name=shared,
                elem_id=f"c{idx}",
                options=options,
                # A single select with nothing chosen still submits its first
                # option — browser and find_form agree on that.
                chosen=draw(st.sampled_from([(), *[(o,) for o in options]])),
            )
        )
    rendered = tuple(o for c in cluster for o in c.options)
    controls, idx = _interleaved(draw, cluster, count)
    unmatched = draw(_TOKEN.filter(lambda t: t not in rendered))
    size = draw(st.integers(min_value=1, max_value=count + 2))
    values = tuple(
        draw(st.sampled_from([*rendered, unmatched])) for _ in range(size)
    )
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        list_overrides=((shared, values),),
    )


@st.composite
def hidden_form_cases(draw: DrawFn) -> FormCase:
    """A ``display:none`` form: in the DOM, but never visible.

    The HTTP transport posts it like any other; the browser transports must
    find it without waiting for it to become visible. Nothing in it can be
    typed into, so no text control is filled: every value is rendered.
    """
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    controls = [replace(c, fill=False) for c in controls]
    controls.append(_single_submit(draw, idx))
    return FormCase(method="POST", controls=tuple(controls), form_hidden=True)


@st.composite
def disabled_cases(draw: DrawFn) -> FormCase:
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        controls.append(_disabled_control(draw, idx))
        idx += 1
    controls.append(_single_submit(draw, idx))
    return FormCase(method="POST", controls=tuple(controls))


@st.composite
def fieldset_cases(draw: DrawFn) -> FormCase:
    """A ``<fieldset disabled>`` around a run of controls.

    A browser submits nothing the fieldset disables, but a control in its
    first ``<legend>`` is exempt, while one in a second ``<legend>`` is
    not. Submit controls sit among the others, so the default submitter
    is the first one the fieldset leaves enabled. Nothing in the
    fieldset is filled: a disabled control cannot be typed into.
    """
    controls, idx = _plain_controls(
        draw, (*_INPUT_KINDS, *_CROSS_KINDS), 0, 1, 4
    )
    for _ in range(draw(st.integers(min_value=0, max_value=2))):
        controls.append(
            _styled_submit(
                draw,
                idx,
                name=draw(st.sampled_from(["", "fs"])),
                activated=False,
            )
        )
        idx += 1
    controls = list(draw(st.permutations(controls)))
    start = draw(st.integers(min_value=0, max_value=len(controls) - 1))
    stop = draw(st.integers(min_value=start + 1, max_value=len(controls)))
    ids = [c.elem_id for c in controls[start:stop]]
    legend = draw(st.integers(min_value=0, max_value=len(ids)))
    second = (
        draw(st.integers(min_value=0, max_value=len(ids) - legend))
        if legend
        else 0
    )
    fieldset = Fieldset(
        legend=tuple(ids[:legend]),
        second_legend=tuple(ids[legend : legend + second]),
        body=tuple(ids[legend + second :]),
    )
    inside = {*ids}
    controls = [
        replace(c, fill=False) if c.elem_id in inside else c for c in controls
    ]
    controls.append(
        _styled_submit(
            draw,
            idx,
            name=draw(st.sampled_from(["", "s0"])),
            activated=False,
        )
    )
    first = next(
        i
        for i, c in enumerate(controls)
        if c.kind == SUBMIT and c.elem_id not in fieldset.disabled
    )
    controls[first] = replace(controls[first], activated=True)
    return FormCase(
        method="POST",
        controls=tuple(controls),
        fieldset=fieldset,
        explicit_submitter=draw(st.booleans()),
    )


@st.composite
def extra_cases(draw: DrawFn) -> FormCase:
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    controls.append(_single_submit(draw, idx))
    n = draw(st.integers(min_value=1, max_value=3))
    extras = tuple((f"x{k}", draw(_WILD)) for k in range(n))
    return FormCase(method="POST", controls=tuple(controls), extras=extras)


@st.composite
def multi_submit_cases(draw: DrawFn) -> FormCase:
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    count = draw(st.integers(min_value=2, max_value=3))
    names = draw(
        st.lists(
            st.sampled_from(["btn", "act", "go", ""]),
            min_size=count,
            max_size=count,
        )
    )
    activated_pos = draw(st.integers(min_value=1, max_value=count - 1))
    for j in range(count):
        controls.append(
            _styled_submit(
                draw, idx, name=names[j], activated=(j == activated_pos)
            )
        )
        idx += 1
    return FormCase(method="POST", controls=tuple(controls))


@st.composite
def buttonless_cases(draw: DrawFn) -> FormCase:
    """A form with no submit control, submitted with no ``submit_selector``.

    The HTTP transport posts the fields alone; a browser submits such a
    form through ``requestSubmit()`` with no submitter (a script's submit),
    which sends the same.
    """
    controls, _ = _plain_controls(draw, _INPUT_KINDS, 0, 0, 4)
    return FormCase(
        method=draw(st.sampled_from(["GET", "POST"])),
        controls=tuple(controls),
        explicit_submitter=False,
    )


@st.composite
def link_submitter_cases(draw: DrawFn) -> FormCase:
    """A form submitted through a link that ``submit_selector`` names.

    The link is no submit control, so the form goes with no submitter
    pair, whatever submit buttons sit beside it.
    """
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    for _ in range(draw(st.integers(min_value=0, max_value=2))):
        controls.append(
            _styled_submit(
                draw,
                idx,
                name=draw(st.sampled_from(["btn", "act", ""])),
                activated=False,
            )
        )
        idx += 1
    controls.append(
        Control(
            kind=LINK,
            name="",
            elem_id=f"c{idx}",
            label=draw(_TOKEN),
            activated=True,
        )
    )
    return FormCase(
        method="POST", controls=tuple(draw(st.permutations(controls)))
    )


@st.composite
def postback_cases(draw: DrawFn) -> FormCase:
    """An ASP.NET postback from a form that has submit controls.

    ``__doPostBack`` sets ``__EVENTTARGET`` and calls ``form.submit()``,
    which sends no submitter: a server that sees a submit control's name
    takes it for the clicked button and ignores ``__EVENTTARGET``. The
    scraper sets the target through ``data=``, with no ``submit_selector``.
    """
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    for name in ("__EVENTTARGET", "__EVENTARGUMENT"):
        controls.append(Control(kind=HIDDEN, name=name, elem_id=f"c{idx}"))
        idx += 1
    for _ in range(draw(st.integers(min_value=1, max_value=3))):
        controls.append(
            _styled_submit(
                draw,
                idx,
                name=draw(st.sampled_from(["btn", "act", ""])),
                activated=False,
            )
        )
        idx += 1
    return FormCase(
        method="POST",
        controls=tuple(draw(st.permutations(controls))),
        scalar_overrides=(("__EVENTTARGET", draw(_TOKEN)),),
        explicit_submitter=False,
        postback=True,
    )


@st.composite
def default_submitter_cases(draw: DrawFn) -> FormCase:
    """Several submit controls, the first unnamed, and no ``submit_selector``.

    Implicit submission activates the form's first submit control in
    document order, named or not. An unnamed one contributes no pair (an
    unnamed image button its bare ``x``/``y``), so a later named control's
    pair must not stand in for it.
    """
    controls, idx = _plain_controls(draw, _INPUT_KINDS, 0, 0, 3)
    count = draw(st.integers(min_value=2, max_value=3))
    for j in range(count):
        name = "" if j == 0 else draw(st.sampled_from(["btn", "act", ""]))
        controls.append(_styled_submit(draw, idx, name=name, activated=j == 0))
        idx += 1
    return FormCase(
        method="POST", controls=tuple(controls), explicit_submitter=False
    )


def _group_override(draw: DrawFn, group: Control) -> str | tuple[str, ...]:
    """An override for *group*: what ``Form.submit(data=)`` would carry.

    A checkbox group takes any subset of its options (``()`` unchecks all)
    as a list in any order, or a lone value as a scalar; a radio group takes
    one value. Either may carry a value no box has, which only a hidden
    input submits.
    """
    unmatched = draw(_TOKEN.filter(lambda t: t not in group.options))
    if group.kind == RADIOS:
        return draw(st.sampled_from([*group.options, unmatched]))
    wanted = _subset(draw, group.options)
    if draw(st.booleans()):
        wanted = (*wanted, unmatched)
    wanted = tuple(draw(st.permutations(wanted)))
    if len(wanted) == 1 and draw(st.booleans()):
        return wanted[0]
    return wanted


@st.composite
def group_override_cases(draw: DrawFn) -> FormCase:
    """Radio/checkbox groups overridden through ``Form.submit(data=)``.

    Each group renders its own checked state, then an override says what it
    must submit instead. The browser transports must uncheck the boxes the
    override dropped and inject a hidden input for a value no box carries,
    so they submit what the HTTP transport posts. The groups sit among
    other fields, so a value submitted anywhere but at its box shows.
    """
    controls, idx = _plain_controls(draw, (TEXT, HIDDEN), 0, 0, 2)
    overrides: list[tuple[str, str | tuple[str, ...]]] = []
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        group = _plain_control(
            draw, draw(st.sampled_from((CHECKBOXES, RADIOS))), idx
        )
        controls.append(group)
        overrides.append((group.name, _group_override(draw, group)))
        idx += 1
    controls = list(draw(st.permutations(controls)))
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        group_overrides=tuple(overrides),
    )


@st.composite
def duplicate_value_group_cases(draw: DrawFn) -> FormCase:
    """A checkbox group in which several boxes carry the same value.

    As rendered, every box checked submits its value, repeats included.
    Overridden, each value the override carries checks one box carrying
    it, the first in document order not yet checked; a value given more
    often than boxes carry it submits the rest as hidden inputs, as a value
    no box carries does.
    """
    controls, idx = _plain_controls(draw, (TEXT, HIDDEN), 0, 0, 2)
    distinct = _tokens(draw, 1, 3)
    shared = draw(st.sampled_from(distinct))
    options = list(distinct)
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        options.insert(draw(st.integers(0, len(options))), shared)
    group = Control(
        kind=CHECKBOXES,
        name=f"n{idx}",
        elem_id=f"c{idx}",
        options=tuple(options),
        chosen=_subset(draw, distinct),
        type_case=draw(_TYPE_CASES),
    )
    idx += 1
    overrides: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    if draw(st.booleans()):
        unmatched = draw(_TOKEN.filter(lambda t: t not in distinct))
        wanted = tuple(
            draw(
                st.lists(
                    st.sampled_from([*options, unmatched]),
                    max_size=len(options) + 1,
                )
            )
        )
        overrides = (
            (
                group.name,
                wanted[0]
                if len(wanted) == 1 and draw(st.booleans())
                else wanted,
            ),
        )
    controls = list(draw(st.permutations([*controls, group])))
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST", controls=tuple(controls), group_overrides=overrides
    )


def _select_override(draw: DrawFn, select: Control) -> str | tuple[str, ...]:
    """An override for *select*: one value, or for a multi-select any subset
    of its options (``()`` deselects all) as a list in any order or a lone
    scalar. Either may carry a value no option has."""
    unmatched = draw(_TOKEN.filter(lambda t: t not in select.options))
    if select.kind == SELECT:
        return draw(st.sampled_from([*select.options, unmatched]))
    wanted = _subset(draw, select.options)
    if draw(st.booleans()):
        wanted = (*wanted, unmatched)
    wanted = tuple(draw(st.permutations(wanted)))
    if len(wanted) == 1 and draw(st.booleans()):
        return wanted[0]
    return wanted


@st.composite
def select_override_cases(draw: DrawFn) -> FormCase:
    """``<select>`` / ``<select multiple>`` overridden through ``data=``.

    Each transport must submit exactly the override. A value no option
    carries is posted as-is by the HTTP transport, so the browser
    transports inject an ``<option>`` for it; the oracle renders that
    option for real. The selects sit among other fields, as in
    :func:`group_override_cases`.
    """
    controls, idx = _plain_controls(draw, (TEXT, HIDDEN), 0, 0, 2)
    overrides: list[tuple[str, str | tuple[str, ...]]] = []
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        select = _plain_control(
            draw, draw(st.sampled_from((SELECT, MULTISELECT))), idx
        )
        controls.append(select)
        overrides.append((select.name, _select_override(draw, select)))
        idx += 1
    controls = list(draw(st.permutations(controls)))
    controls.append(_single_submit(draw, idx))
    return FormCase(
        method="POST",
        controls=tuple(controls),
        select_overrides=tuple(overrides),
    )


def _around(
    draw: DrawFn, first: Control, second: Control, idx: int
) -> tuple[Control, ...]:
    """``first`` and ``second`` with uniquely named fields between them.

    One or two text/hidden fields always sit between the two, so a value
    submitted at the wrong one shows; up to one more sits at either end.
    The form ends with a submit control.
    """
    before, idx = _plain_controls(draw, (TEXT, HIDDEN), idx, 0, 1)
    middle, idx = _plain_controls(draw, (TEXT, HIDDEN), idx, 1, 2)
    after, idx = _plain_controls(draw, (TEXT, HIDDEN), idx, 0, 1)
    return (
        *before,
        first,
        *middle,
        second,
        *after,
        _single_submit(draw, idx),
    )


@st.composite
def split_group_cases(draw: DrawFn) -> FormCase:
    """A radio/checkbox group split in two by other fields, overridden.

    The browser checks the boxes carrying the values wherever they sit, so
    each submits at its box, on either side of the fields between.
    """
    kind = draw(st.sampled_from((CHECKBOXES, RADIOS)))
    options = _tokens(draw, 2, 5)
    cut = draw(st.integers(min_value=1, max_value=len(options) - 1))
    halves = (options[:cut], options[cut:])
    if kind == RADIOS:
        # One radio checked in the whole group, or none.
        chosen = draw(st.sampled_from([(), *[(o,) for o in options]]))
    else:
        chosen = _subset(draw, options)
    first, second = (
        Control(
            kind=kind,
            name="n0",
            elem_id=f"c{j}",
            options=half,
            chosen=tuple(o for o in half if o in chosen),
            type_case=draw(_TYPE_CASES),
        )
        for j, half in enumerate(halves)
    )
    whole = Control(kind=kind, name="n0", elem_id="c0", options=options)
    return FormCase(
        method="POST",
        controls=_around(draw, first, second, 2),
        group_overrides=(("n0", _group_override(draw, whole)),),
    )


@st.composite
def split_select_cases(draw: DrawFn) -> FormCase:
    """Two same-named ``<select multiple>`` with other fields between.

    Each select takes the override's values its options carry that the
    other has not taken, and submits them where it sits; a value neither
    carries goes to the first. Overriding with exactly what the selects
    render submits the form as rendered.
    """
    pool = _tokens(draw, 2, 5)
    selects: list[Control] = []
    for j in range(2):
        options = tuple(
            draw(st.lists(st.sampled_from(pool), min_size=1, unique=True))
        )
        selects.append(
            Control(
                kind=MULTISELECT,
                name="n0",
                elem_id=f"c{j}",
                options=options,
                chosen=_subset(draw, options),
            )
        )
    first, second = selects
    rendered = tuple(o for c in selects for o in c.options if o in c.chosen)
    whole = Control(
        kind=MULTISELECT,
        name="n0",
        elem_id="c0",
        options=tuple(dict.fromkeys((*first.options, *second.options))),
    )
    override = (
        rendered if draw(st.booleans()) else _select_override(draw, whole)
    )
    return FormCase(
        method="POST",
        controls=_around(draw, first, second, 2),
        select_overrides=(("n0", override),),
    )


@st.composite
def blank_postback_cases(draw: DrawFn) -> FormCase:
    """A :func:`postback_cases` form whose ``__EVENTTARGET`` is set blank.

    A blank target is no postback: the form is submitted with its first
    submit control, as with no target at all.
    """
    case = draw(postback_cases())
    first = next(c for c in case.controls if c.kind == SUBMIT)
    return replace(
        case,
        controls=tuple(
            replace(c, activated=c is first) for c in case.controls
        ),
        scalar_overrides=(("__EVENTTARGET", ""),),
        postback=False,
    )


@st.composite
def deferred_cases(draw: DrawFn) -> FormCase:
    """Overridden forms whose overrides are resolvers returning them.

    A resolver's result is placed where the value itself would be: at the
    boxes and options carrying it, at each control of a repeated name, and
    with the submit control it leaves the form to.
    """
    case = draw(
        st.one_of(
            group_override_cases(),
            split_group_cases(),
            duplicate_value_group_cases(),
            select_override_cases(),
            split_select_cases(),
            duplicate_fill_cases(),
            ragged_fill_cases(),
            shared_scalar_cases(),
            repeated_select_cases(),
            postback_cases(),
            blank_postback_cases(),
            extra_cases(),
        )
    )
    return replace(case, deferred=True)


# Punctuation a field name may carry, every character a CSS selector treats
# specially among it: a quote or backslash ends or escapes a ``[name="…"]``
# string, the rest are combinators and attribute syntax. No letter or
# digit, so a decorated name keeps its synthetic one inside it: names the
# base case kept apart stay apart, and names it shared stay shared.
_NAME_NOISE = st.text(
    st.sampled_from(string.punctuation + " "), min_size=1, max_size=3
)


def _renamed(draw: DrawFn, case: FormCase) -> FormCase:
    """``case`` with every field name wrapped in drawn punctuation.

    One decoration per name, so a cluster, a group and an override still
    address the same name; an unnamed submit control stays unnamed.
    """
    noise: dict[str, str] = {}

    def rename(name: str) -> str:
        if not name:
            return name
        if name not in noise:
            noise[name] = f"{draw(_NAME_NOISE)}{name}{draw(_NAME_NOISE)}"
        return noise[name]

    def keyed(pairs: tuple[tuple[str, T], ...]) -> tuple[tuple[str, T], ...]:
        return tuple((rename(name), value) for name, value in pairs)

    return replace(
        case,
        controls=tuple(replace(c, name=rename(c.name)) for c in case.controls),
        extras=keyed(case.extras),
        list_overrides=keyed(case.list_overrides),
        group_overrides=keyed(case.group_overrides),
        select_overrides=keyed(case.select_overrides),
        scalar_overrides=keyed(case.scalar_overrides),
    )


@st.composite
def wild_name_cases(draw: DrawFn) -> FormCase:
    """Any of the cases above, with field names no selector can carry raw.

    A name is markup like any other attribute — the HTML escapes it — but
    the browser fill path looks controls up by it. Every case kind is drawn
    from, since each reaches that lookup a different way: a replayed
    default, a positional or scalar override, a group, a select, an extra.
    """
    case = draw(
        st.one_of(
            happy_cases(),
            cross_type_cases(),
            get_multivalue_cases(),
            duplicate_name_cases(),
            duplicate_fill_cases(),
            ragged_fill_cases(),
            shared_scalar_cases(),
            repeated_select_cases(),
            hidden_form_cases(),
            disabled_cases(),
            fieldset_cases(),
            extra_cases(),
            multi_submit_cases(),
            link_submitter_cases(),
            default_submitter_cases(),
            buttonless_cases(),
            group_override_cases(),
            split_group_cases(),
            duplicate_value_group_cases(),
            select_override_cases(),
            split_select_cases(),
        )
    )
    return _renamed(draw, case)
