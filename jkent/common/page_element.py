"""The page element (:class:`PageElement`) and its value objects.

A page element is always backed by static parsed HTML: it wraps a raw lxml
``HtmlElement`` (``self._element``) and the base URL the HTML came from. The
driver is responsible for obtaining that HTML, whether over HTTP or by
serializing a rendered Playwright DOM — there is no browser-backed variant,
so there is one implementation and one name.

:class:`PageElement` provides:

- the high-level API scrapers use — ``query(XPath(...))`` /
  ``query(CSS(...))``, ``query_strings``, ``find_form``, ``find_links`` —
  which takes explicit :class:`~jkent.common.selectors.Selector` values, and
- the low-level ``checked_xpath``/``checked_css`` string-selector forms,
  whose grammar is fixed by the method name (scrapers rarely call them
  directly).

Every one of them routes through ``_checked``, the single count-validated
query engine. Element results are re-wrapped as :class:`PageElement`, so a
query on a page element yields page elements — there is no separate wrapper
object and no re-wrapping pass.

Query recording is driven entirely by the active ``SelectorObserver`` (see
:mod:`jkent.common.selector_observer`); the checked queries report to it, so
this class holds no observer state.

The value objects a query produces — :class:`Form`, :class:`FormField` and
:class:`Link` — live here too, since the page-element API is where scrapers
obtain them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypeGuard, cast, overload
from urllib.parse import urljoin

from lxml import html
from lxml.html import HtmlElement

from jkent.common.exceptions import (
    HTMLStructuralAssumptionException,
    ScraperConfigError,
)
from jkent.common.request import HttpMethod, HTTPRequestParams, Request
from jkent.common.selector_observer import SelectorQuery, get_active_observer
from jkent.common.selectors import (
    CSS,
    ElementQuery,
    QueryResult,
    Selector,
    XPath,
)

# ViaLink and ViaFormSubmit are defined in via so that Request.via can be
# typed directly. They are imported here because the page-element API is
# where scrapers produce them.
from jkent.common.via import (
    FieldData,
    FieldResolver,
    FieldValue,
    FormPlaceholder,
    ViaFormSubmit,
    ViaLink,
)
from jkent.contracts import ensure, require

# A ``submit_selector`` picks the activated submit control. We resolve it
# against the parsed FormFields, which retain only the id, name and value
# attributes, so we extract attribute-equality predicates on those three:
# CSS ``[attr=val]``/``#id`` and XPath ``[@attr=val]``. The activated control
# is the first submit satisfying every extracted predicate, mirroring how the
# Playwright transport's ``form.query_selector`` picks the first DOM-order
# match. Selectors we can't express this way (positional, class- or
# structure-based) yield no predicates and fall back to the first submit.
_SUBMIT_ATTR_PREDICATE = re.compile(
    r"""\[\s*@?(?P<attr>id|name|value)\s*=\s*
        (?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\]\s'"]+))\s*\]""",
    re.VERBOSE,
)
_CSS_ID_SELECTOR = re.compile(r"#(?P<id>[-\w]+)")

# XPath predicates true of a form control that is not disabled. A control is
# disabled by its own ``disabled`` attribute, and by any ``<fieldset
# disabled>`` it sits in, unless it sits in that fieldset's first
# ``<legend>`` child. Every such fieldset is an ancestor; the ones whose
# first legend holds the control are found through that legend, so the
# control is enabled when the two counts agree.
_ENABLED = (
    "[not(@disabled)]"
    "[count(ancestor::fieldset[@disabled]) = count("
    "ancestor::legend[not(preceding-sibling::legend)]"
    "/parent::fieldset[@disabled])]"
)


def _normalize_selector_key(key: str | Selector) -> str:
    """Unwrap a ``CSS``/``XPath`` ``data`` key to the plain field name.

    Scrapers may wrap a field name in a :class:`Selector` for symmetry with the
    rest of a form spec (``data={CSS("ctl00$name"): ...}``). The override map is
    keyed by raw ``FormField.name``, so we use the selector's ``value`` — which
    for these name-as-selector keys is the field name itself.

    Args:
        key: A ``data`` key, wrapped or plain.

    Returns:
        The raw field name the override map is keyed by.
    """
    return key.value if isinstance(key, Selector) else key


def _normalize_submit_selector(
    submit_selector: Selector | None,
) -> str | None:
    """Render a ``submit_selector`` as a string the transport can resolve.

    The selector is tagged with its grammar engine (``css=``/``xpath=``) so
    the Playwright transport's ``query_selector`` resolves it unambiguously —
    important for XPath, whose ``nth`` form (``(//…)[1]``) Playwright would
    not auto-detect as XPath. A bare string is not accepted: leaving the
    grammar to Playwright's auto-detection is the guess :class:`Selector`
    exists to remove. The ``id``/``name``/``value`` predicate extraction in
    :func:`_submit_selector_predicates` is unaffected by the engine prefix.

    Args:
        submit_selector: The caller's submit control selector, or ``None``.

    Returns:
        The engine-prefixed selector string, or ``None`` when unset.
    """
    if submit_selector is None:
        return None
    return submit_selector.for_playwright()


def _submit_selector_predicates(selector: str) -> list[tuple[str, str]]:
    """Extract the ``(attr, value)`` equality predicates a selector implies.

    Only ``id``/``name``/``value`` are recognized — the attributes a
    ``FormField`` retains.

    Args:
        selector: The submit control selector, engine prefix included.

    Returns:
        One ``(attr, value)`` pair per recognized predicate; empty for a
        selector with none, which then falls back to the first submit
        control.
    """
    predicates: list[tuple[str, str]] = []
    for m in _SUBMIT_ATTR_PREDICATE.finditer(selector):
        value = next(
            g
            for g in (m.group("dq"), m.group("sq"), m.group("bare"))
            if g is not None
        )
        predicates.append((m.group("attr"), value))
    # Match a CSS ``#id`` only outside any ``[...]`` predicate, so a '#' inside
    # e.g. ``[value="#fff"]`` is not mistaken for an id selector.
    outside_predicates = re.sub(r"\[[^\]]*\]", "", selector)
    predicates += [
        ("id", m.group("id"))
        for m in _CSS_ID_SELECTOR.finditer(outside_predicates)
    ]
    return predicates


@dataclass(frozen=True)
class FormField:
    """Represents a single form field.

    Attributes:
        name: The field's name attribute. Empty only for a submit/image
            control, which is kept so that an unnamed first submit control
            is still the form's default submitter.
        field_type: Type of field (input, select, textarea, etc). A
            ``<select multiple>`` is ``"select-multiple"``, with one field
            per option.
        value: Current/default value.
        options: For select elements, list of option values.
        element_id: The control's ``id`` attribute, when present. Lets
            ``Form.submit`` match a ``#id`` ``submit_selector`` to the activated
            submit button so only that button's name/value is sent.
        checked: ``False`` for a checkbox or radio rendered unchecked, or an
            option of a ``<select multiple>`` rendered unselected. It
            submits nothing, and is kept so that a ``Form.submit`` override
            can check or select it where it sits.
        select: For an option of a ``<select multiple>``, which select it
            belongs to: the position of the select's first option among
            the form's fields. Same-named selects each submit an
            override's values at their own position.
    """

    name: str
    field_type: str
    value: str | None
    options: list[str] | None = None
    element_id: str | None = None
    checked: bool = True
    select: int | None = None


@dataclass(frozen=True)
class ElementAttrs:
    """The attributes of a form's element a ``submit_selector`` can name.

    Attributes:
        element_id: Its ``id`` attribute, when present.
        name: Its ``name`` attribute, when present.
        value: Its ``value`` attribute, when present.
    """

    element_id: str | None
    name: str | None
    value: str | None

    def matches(self, predicates: list[tuple[str, str]]) -> bool:
        """Whether every ``(attr, value)`` predicate holds of it.

        Args:
            predicates: What :func:`_submit_selector_predicates` extracted.

        Returns:
            Whether the element satisfies all of them.
        """
        attrs = {"id": self.element_id, "name": self.name, "value": self.value}
        return all(attrs.get(attr) == value for attr, value in predicates)


def _has_no_none(items: list[str | None]) -> TypeGuard[list[str]]:
    return None not in items


def _merge_override(
    default: str | list[str] | None,
    override: str | list[str | None] | FieldResolver,
) -> FieldValue | FieldResolver:
    """Resolve one ``Form.submit(data=)`` override against the rendered default.

    A scalar, a :data:`FieldResolver`, or a list with no ``None`` replaces the
    default wholesale (the historical behaviour). A list containing ``None``
    fills repeated same-named controls positionally, with each ``None`` keeping
    the parsed default at that position — so the result is concrete (no
    ``None`` reaches the wire) and the HTTP and Playwright transports submit
    identical data. Positions past the rendered defaults take the override
    verbatim; a trailing ``None`` with no default to fall back to is dropped.

    Args:
        default: The value parsed off the page, as rendered.
        override: What the caller passed for this field name.

    Returns:
        The concrete value (or resolver) to submit for this field.
    """
    if not isinstance(override, list) or _has_no_none(override):
        return override
    defaults = (
        default
        if isinstance(default, list)
        else ([] if default is None else [default])
    )
    resolved: list[str] = []
    for i, item in enumerate(override):
        if item is None:
            if i < len(defaults):
                resolved.append(defaults[i])
        else:
            resolved.append(item)
    return resolved


#: How a control takes an override's values: ``"value"`` one per control,
#: in document order; a ``"checkbox"``, a ``"radio"`` and an ``"option"``
#: of a ``<select multiple>`` by carrying the value.
_SlotKind = Literal["value", "checkbox", "radio", "option"]


@dataclass(frozen=True)
class _Slot:
    """One place in a form's submission, in document order.

    Attributes:
        name: The name it submits under.
        value: The value it submits, or would submit if checked.
        kind: How it takes an override's values.
        checked: Whether it submits as rendered: ``False`` only for a box
            or option rendered unchecked/unselected.
        select: For an ``"option"``, which ``<select multiple>`` it is in.
    """

    name: str
    value: str
    kind: _SlotKind = "value"
    checked: bool = True
    select: int | None = None


def _fill_positions(
    slots: list[_Slot], members: list[int], values: list[str]
) -> tuple[list[tuple[int, str]], list[str]]:
    """Give each submitting control one value, in document order.

    Returns:
        ``(slot index, value)`` for each value placed, and the values left
        over.
    """
    positions = [i for i in members if slots[i].checked]
    return list(zip(positions, values)), values[len(positions) :]


def _check_boxes(
    slots: list[_Slot], members: list[int], values: list[str]
) -> tuple[list[tuple[int, str]], list[str]]:
    """Check one box per value, the first carrying it in document order.

    Checking a radio unchecks the group's others, so of the radios
    claimed only the last stays checked. What no checked box submits is
    left over, in the caller's order.

    Returns:
        ``(slot index, value)`` for each value placed, and the values left
        over.
    """
    wanted = list(values)
    claimed: list[int] = []
    for i in members:
        if slots[i].value in wanted:
            wanted.remove(slots[i].value)
            claimed.append(i)
    radios = [i for i in claimed if slots[i].kind == "radio"]
    checked = [
        i for i in claimed if slots[i].kind != "radio" or i == radios[-1]
    ]
    unsent = list(values)
    for i in checked:
        unsent.remove(slots[i].value)
    return [(i, slots[i].value) for i in checked], unsent


def _select_options(
    slots: list[_Slot], members: list[int], values: list[str]
) -> tuple[list[tuple[int, str]], list[str]]:
    """Select each distinct value, at its ``<select multiple>``'s position.

    Each value selects one option carrying it: one already selected if any
    is, else the first in document order, so of several same-named selects
    the one that submits a value as rendered keeps it. A select's selected
    options submit where it sits, in option order; a value no option
    carries follows the first select's, and the browser transport adds it
    to that select as an option.

    Returns:
        ``(slot index, value)`` for each value placed, and the values left
        over.
    """
    wanted = list(dict.fromkeys(values))
    chosen: set[int] = set()
    for rendered in (True, False):
        for i in members:
            if slots[i].checked == rendered and slots[i].value in wanted:
                wanted.remove(slots[i].value)
                chosen.add(i)
    selects: dict[int | None, list[int]] = {}
    for i in members:
        selects.setdefault(slots[i].select, []).append(i)
    placed = [
        (options[0], slots[i].value)
        for options in selects.values()
        for i in options
        if i in chosen
    ]
    return [*placed, *((members[0], value) for value in wanted)], []


def _merge_overrides(
    slots: list[_Slot],
    overrides: Mapping[str, str | list[str | None] | FieldResolver],
) -> FieldData:
    """Lay ``Form.submit(data=)`` overrides over the rendered form.

    An overridden name's values (see :func:`_merge_override` for what they
    are) go where a browser submits them once the browser transport has
    filled the form. A name carried only by checkboxes/radios checks the
    box carrying each value; one carried by a ``<select multiple>``
    selects the options carrying them, at the select's position, in option
    order. Any other name's values take its submitting controls' positions
    in turn: a control past the last value submits nothing. A scalar is
    one value. Values left over — past the last control, or carried by no
    box — go after the rendered fields, where the browser transport
    appends them as hidden inputs, in the order of their names' first
    pairs. A name no control carries is appended after those. A name that
    places no value at all stays as an empty list at its first control,
    so the browser transport still clears its rendered controls.

    A resolver's values are not known yet, so it stands in once, at its
    name's first control; :meth:`Request.resolve_deferred_fields` merges
    the overrides again once it has the result.

    Args:
        slots: The rendered form's submission places, in document order.
        overrides: The caller's overrides by plain field name.

    Returns:
        The merged pairs, in the order the HTTP transport posts them.
    """
    members_by_name: dict[str, list[int]] = {}
    for i, slot in enumerate(slots):
        members_by_name.setdefault(slot.name, []).append(i)
    # What each slot submits: its rendered value unless overridden.
    placed: list[FieldData] = [
        [(slot.name, slot.value)] if slot.checked else [] for slot in slots
    ]
    leftovers: list[tuple[int, FieldData]] = []
    unrendered: FieldData = []
    for name, override in overrides.items():
        members = members_by_name.get(name)
        if members is None:
            merged = _merge_override(None, override)
            if isinstance(merged, list):
                unrendered.extend(
                    [(name, value) for value in merged] or [(name, [])]
                )
            else:
                unrendered.append((name, merged))
            continue
        rendered = [slots[i].value for i in members if slots[i].checked]
        merged = _merge_override(rendered or None, override)
        kinds = {slots[i].kind for i in members}
        for i in members:
            placed[i] = []
        left: list[str] = []
        if callable(merged):
            placed[members[0]].append((name, merged))
        else:
            values = [*merged] if isinstance(merged, list) else [merged]
            fill = (
                _check_boxes
                if kinds <= {"checkbox", "radio"}
                else _select_options
                if kinds == {"option"}
                else _fill_positions
            )
            filled, unsent = fill(slots, members, values)
            for i, value in filled:
                placed[i].append((name, value))
            left = [*unsent]
        if not any(placed[i] for i in members):
            placed[members[0]].append((name, []))
        if left:
            first = next(i for i in members if placed[i])
            leftovers.append((first, [(name, value) for value in left]))
    out: FieldData = [pair for pairs in placed for pair in pairs]
    for _, pairs in sorted(leftovers, key=lambda entry: entry[0]):
        out.extend(pairs)
    out.extend(unrendered)
    return out


def _slot_kind(field_type: str) -> _SlotKind:
    """How a field of ``field_type`` takes an override's values.

    Returns:
        The slot kind for that field type.
    """
    if field_type == "checkbox":
        return "checkbox"
    if field_type == "radio":
        return "radio"
    if field_type == "select-multiple":
        return "option"
    return "value"


def _submitter_pairs(field: FormField) -> list[tuple[str, str]]:
    """What the activated submit control itself submits.

    An image button sends where it was clicked, ``name.x``/``name.y`` (bare
    ``x``/``y`` when it is unnamed), and never its ``name=value``. There is
    no click here, so the point is ``0``/``0``, which is also what a
    browser's ``requestSubmit`` sends. Any other unnamed control sends
    nothing.

    Args:
        field: The activated submit or image control.

    Returns:
        Its pairs, in the order a browser sends them.
    """
    if field.field_type == "image":
        prefix = f"{field.name}." if field.name else ""
        return [(f"{prefix}x", "0"), (f"{prefix}y", "0")]
    if not field.name:
        return []
    return [(field.name, field.value or "")]


def _resolved(value: FieldValue) -> str | list[str | None]:
    """A resolver's result as the override it stands for.

    Returns:
        ``value``, a list copied to the override's item type.
    """
    return list[str | None](value) if isinstance(value, list) else value


def _sets_event_target(field_data: FieldData) -> bool:
    """Whether ``field_data`` sets ``__EVENTTARGET``, as a postback does.

    The browser transports' test, so both sides take the same path.

    Args:
        field_data: The merged pairs the form would submit.

    Returns:
        Whether an ``__EVENTTARGET`` pair carries a value, a resolver
        included.
    """
    return any(
        name == "__EVENTTARGET" and bool(value) for name, value in field_data
    )


@dataclass(frozen=True)
class Form:
    """Represents an HTML <form> element with its fields and submission details.

    Form is a pure value object constructed from parsed HTML — it performs no I/O.

    Attributes:
        action: Resolved absolute URL for form submission.
        method: HTTP method (GET or POST).
        fields: List of form fields.
        selector: The :class:`Selector` that found this form (for replay by
            Playwright). Its grammar travels with it, so submit() need not
            re-derive it.
        other_elements: Every enabled element in the form, other than a
            submit control, that carries an ``id``, ``name`` or ``value``,
            in document order: what a ``submit_selector`` names when it
            names no submit control, such as an ASP.NET ``LinkButton``.
    """

    action: str
    method: str
    fields: list[FormField]
    selector: Selector
    other_elements: tuple[ElementAttrs, ...] = ()

    def get_field(self, name: str) -> FormField | None:
        """Get the first field submitting under a name.

        Args:
            name: The field name to find.

        Returns:
            The first checked FormField with the matching name, or None if
            not found.
        """
        for field in self.fields:
            if field.name == name and field.checked:
                return field
        return None

    def _activated_submit(
        self, submit_selector: str | None
    ) -> FormField | None:
        """The one submit/image control whose name/value a browser would send.

        A browser includes only the activated submit control. When
        ``submit_selector`` carries an id/name/value predicate (``#id``,
        ``[name=…]``, ``[value=…]`` in CSS, or the ``[@attr=…]`` XPath form) we
        return the first submit matching every such predicate — the same
        control the Playwright transport's ``form.query_selector`` would click,
        so a non-first button sends *that* button's name/value. When the
        predicates match no submit control but do match another element of
        the form (a link, say), the browser transports submit with no
        submitter, so there is none. Otherwise — no selector, or one we
        can't resolve against the parsed fields (positional, class- or
        structure-based) — we fall back to the first submit control,
        matching a browser's implicit-submission default and the prior behavior.

        That fallback also covers a selector whose predicates match nothing
        in the form, a disabled control included. This is deliberate, and
        differs from the browser transports, which fail the request as a
        transient when ``submit_selector`` matches nothing.

        Returns:
            The activated ``FormField``, or None when the form has no submit
            control (e.g. a JS/``__EVENTTARGET`` submission) or
            ``submit_selector`` names an element that is not one.
        """
        submits = [
            f for f in self.fields if f.field_type in ("submit", "image")
        ]
        if not submits:
            return None
        if submit_selector:
            predicates = _submit_selector_predicates(submit_selector.strip())
            if predicates:
                for field in submits:
                    attrs = ElementAttrs(
                        field.element_id, field.name, field.value
                    )
                    if attrs.matches(predicates):
                        return field
                if any(e.matches(predicates) for e in self.other_elements):
                    return None
        return submits[0]

    def _slots(self, activated_submit: FormField | None) -> list[_Slot]:
        """One slot per control, in document order.

        A browser submits only the activated submit control's pairs, not
        every submit button in the form.

        Args:
            activated_submit: The submit control the form is submitted
                with, or ``None`` for none.

        Returns:
            The form's submission places.
        """
        slots: list[_Slot] = []
        for field in self.fields:
            if field.field_type in ("submit", "image"):
                if field is activated_submit:
                    slots.extend(
                        _Slot(name, value)
                        for name, value in _submitter_pairs(field)
                    )
                continue
            slots.append(
                _Slot(
                    field.name,
                    field.value or "",
                    _slot_kind(field.field_type),
                    field.checked,
                    field.select,
                )
            )
        return slots

    def _field_data(
        self,
        overrides: Mapping[str, str | list[str | None] | FieldResolver],
        submit_string: str | None,
    ) -> FieldData:
        """The pairs the form submits with ``overrides`` laid over it.

        Without a ``submit_selector``, overrides that set
        ``__EVENTTARGET`` are an ASP.NET postback, which the browser
        transports fire with a bare ``form.submit()``: no submitter, so no
        submit control's pair, since ASP.NET would take any button's pair
        for the event. Set through a resolver, the target is only known
        once its result is, so until then it counts as set.

        Args:
            overrides: The caller's overrides by plain field name.
            submit_string: The engine-prefixed ``submit_selector``, if any.

        Returns:
            The merged pairs, in the order the HTTP transport posts them.
        """
        posts_back = submit_string is None and _sets_event_target(
            _merge_overrides(self._slots(None), overrides)
        )
        activated_submit = (
            None if posts_back else self._activated_submit(submit_string)
        )
        return _merge_overrides(self._slots(activated_submit), overrides)

    def submit(
        self,
        data: Mapping[str | Selector, str | list[str | None] | FieldResolver]
        | None = None,
        submit_selector: Selector | None = None,
        request_params: dict[str, Any] | None = None,
        **request_kwargs: Any,
    ) -> Request:
        """Submit the form as a request.

        Only one submit control's name/value is included, matching what a
        browser sends. ``submit_selector`` chooses which (by id/name/value —
        see :meth:`_activated_submit`); without it, the first submit control is
        used, as on implicit submission. A different button's value can also be
        forced via ``data``. Without a ``submit_selector``, ``data`` that
        sets ``__EVENTTARGET`` is an ASP.NET postback, which the browser
        transports fire with a bare ``form.submit()``: no submit control's
        pair is included then.

        Args:
            data: Optional field overrides (merged with defaults). A list
                value submits repeated keys (checkbox groups, multi-selects)
                and fills repeated same-named controls positionally; a ``None``
                entry keeps that position's rendered default (it is still
                submitted, just unchanged), so a caller can override some of a
                group's controls without restating the rest. A checkbox/radio
                group instead checks the boxes carrying the values, and a
                ``<select multiple>`` selects the options carrying them, so
                each submits in document order, as a browser does. A zero-arg
                async
                callable defers the value: the driver awaits it when the
                yielded request is enqueued (see
                :meth:`Request.resolve_deferred_fields`), so a scraper can
                fetch e.g. a captcha solution from an external service.
            submit_selector: Optional ``CSS``/``XPath`` selector for the
                submit element (relative to the form). One that matches
                nothing falls back to the first submit control here, while
                the browser transports fail the request on it.
            request_params: Optional HTTPRequestParams field overrides (e.g.
                {"timeout": 30}). Wins over the form-derived values, except for
                url/method/params/data which are always set by the form.
            **request_kwargs: Additional kwargs passed to Request constructor.
                Common ones: step, accumulated_data, archive, expected_type,
                priority, deduplication_key, permanent.

        Returns:
            Request with the form's action as URL, method as HTTP method,
            and via set to ViaFormSubmit for Playwright replay.
        """
        # The engine-prefixed string form: what the transport resolves and
        # what the via stores.
        submit_string = _normalize_submit_selector(submit_selector)
        by_name = {
            _normalize_selector_key(key): override
            for key, override in (data or {}).items()
        }

        def merge(resolved: Mapping[int, FieldValue]) -> FieldData:
            return self._field_data(
                {
                    name: _resolved(resolved[id(override)])
                    if callable(override)
                    else override
                    for name, override in by_name.items()
                },
                submit_string,
            )

        field_data = self._field_data(
            {
                name: FormPlaceholder(override, merge)
                if callable(override)
                else override
                for name, override in by_name.items()
            },
            submit_string,
        )

        # Create request based on method
        method_enum = (
            HttpMethod.POST
            if self.method.upper() == "POST"
            else HttpMethod.GET
        )

        # For GET forms, field data becomes query parameters
        # For POST forms, field data becomes form-encoded body
        if method_enum == HttpMethod.GET:
            http_params = HTTPRequestParams(
                url=self.action, method=method_enum, params=field_data
            )
        else:
            http_params = HTTPRequestParams(
                url=self.action,
                method=method_enum,
                data=field_data,
            )

        # Set defaults for step if not provided
        request_kwargs.setdefault("step", "")
        if request_params:
            overrides = {
                k: v
                for k, v in request_params.items()
                if k not in {"url", "method", "params", "data"}
            }
            http_params = replace(http_params, **overrides)
        return Request(
            request=http_params,
            via=ViaFormSubmit(
                form_selector=self.selector,
                submit_selector=submit_string,
                field_data=field_data,
                description=f"form at {self.selector}",
            ),
            **request_kwargs,
        )


@dataclass(frozen=True)
class Link:
    """Represents an HTML <a> element with its resolved URL and text.

    Link is a pure value object — it performs no I/O.

    Attributes:
        url: Resolved absolute URL from the href attribute.
        text: Visible text content of the link.
        selector: The :class:`Selector` that found this link (for replay by
            Playwright). Its grammar travels with it, so follow() need not
            re-derive it.
    """

    url: str
    text: str
    selector: Selector

    def follow(self, **request_kwargs: Any) -> Request:
        """Follow the link as a request.

        Args:
            **request_kwargs: Additional kwargs passed to the Request
                constructor. Common ones: step, accumulated_data,
                archive, expected_type, priority, deduplication_key,
                permanent.

        Returns:
            Request with the link's URL and via set to ViaLink
            for Playwright replay.
        """
        return Request(
            request=HTTPRequestParams(url=self.url, method=HttpMethod.GET),
            via=ViaLink(
                selector=self.selector,
                description=f"link: {self.text}",
            ),
            **request_kwargs,
        )


class PageElement:
    """Page element backed by a raw lxml ``HtmlElement``.

    Holds the wrapped element as ``self._element`` and the base URL as
    ``self._request_url`` (used both for error context and as the base for
    resolving relative URLs). The checked queries wrap their element results
    in ``PageElement``, so nested queries return page elements directly.
    """

    def __init__(self, element: HtmlElement, request_url: str = "") -> None:
        """Initialize the page element.

        Args:
            element: The lxml HtmlElement to wrap.
            request_url: Base URL for resolving relative URLs and for error
                context.
        """
        self._element = element
        self._request_url = request_url

    @overload
    def checked_xpath(
        self,
        xpath: str,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
        *,
        type: type[str],
    ) -> list[str]: ...

    @overload
    def checked_xpath(
        self,
        xpath: str,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
    ) -> list[PageElement]: ...

    def checked_xpath(
        self,
        xpath: str,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
        *,
        type: type[str] | None = None,
    ) -> list[PageElement] | list[str]:
        """Execute XPath query with count validation.

        Args:
            xpath: XPath expression to execute.
            description: Human-readable description of what's being selected.
            min_count: Minimum number of elements expected (default: 1).
            max_count: Maximum number of elements expected (None = unlimited).
            type: Pass `str` to return only string results (text/attributes).
                If omitted, returns only PageElements (filtering out
                any string results).

        Returns:
            List of matching results filtered by type. By default returns
            PageElements; pass type=str for string results.
            Filtering happens before count validation: min/max bounds
            apply to results of the requested type only, so a
            string-returning XPath without type=str counts as 0 elements.
            A count outside the bounds raises
            :class:`HTMLStructuralAssumptionException` instead of returning.

        Example::

            tree = PageElement(lxml.html.fromstring(html))
            # Get elements (default)
            cases = tree.checked_xpath("//tr[@class='case']", "cases")
            # Get text/attributes
            hrefs = tree.checked_xpath("//a/@href", "links", type=str)
        """
        if type is str:
            return self._checked(
                XPath(xpath), description, min_count, max_count, strings=True
            )
        return self._checked(XPath(xpath), description, min_count, max_count)

    def checked_css(
        self,
        selector: str,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
    ) -> list[PageElement]:
        """Execute CSS selector query with count validation.

        Args:
            selector: CSS selector expression.
            description: Human-readable description of what's being selected.
            min_count: Minimum number of elements expected (default: 1).
            max_count: Maximum number of elements expected (None = unlimited).

        Returns:
            List of matching PageElements. Each element is wrapped to
            support nested checked queries. A count outside the bounds
            raises :class:`HTMLStructuralAssumptionException` instead.

        Example::

            tree = PageElement(lxml.html.fromstring(html))
            # Expect exactly 1 case name
            case_name = tree.checked_css("h1.case-name", "case name")
            # Expect at least 5 case divs
            cases = tree.checked_css("div.case", "case divs", min_count=5)
            # Nested queries work
            for case in cases:
                title = case.checked_css("h2.title", "title", min_count=1)
        """
        return self._checked(CSS(selector), description, min_count, max_count)

    @overload
    def _checked(
        self,
        selector: Selector,
        description: str,
        min_count: int,
        max_count: int | None,
        *,
        strings: Literal[True],
    ) -> list[str]: ...

    @overload
    def _checked(
        self,
        selector: Selector,
        description: str,
        min_count: int,
        max_count: int | None,
        *,
        strings: Literal[False] = ...,
    ) -> list[PageElement]: ...

    @require(
        lambda min_count, max_count: (  # pyrefly: ignore[implicit-any-lambda]
            min_count >= 0 and (max_count is None or max_count >= min_count)
        ),
        "expected-count bounds form a valid (possibly open) interval",
    )
    @ensure(
        lambda result, min_count, max_count: (  # pyrefly: ignore[implicit-any-lambda]
            min_count <= len(result)
            and (max_count is None or len(result) <= max_count)
        ),
        "a returned result list always satisfies the caller's bounds — "
        "out-of-bounds counts raise instead",
    )
    def _checked(
        self,
        selector: Selector,
        description: str,
        min_count: int,
        max_count: int | None,
        *,
        strings: bool = False,
    ) -> list[str] | list[PageElement]:
        """The count-validated query engine behind every selector method.

        Runs ``selector`` in its own grammar, keeps only results of the
        requested kind (strings, or elements wrapped as page elements),
        reports them to the active observer, and enforces the bounds.
        Filtering happens before the count, so the observer's recorded
        match count is the count the bounds were checked against.

        Args:
            selector: The selector to run, in its own grammar.
            description: What the caller is selecting, for error messages.
            min_count: Fewest results the caller will accept.
            max_count: Most it will accept, or ``None`` for unlimited.
            strings: Keep string results rather than elements.

        Returns:
            The results of the requested kind. A count outside the bounds
            raises :class:`HTMLStructuralAssumptionException` from
            :meth:`_validate_count` instead of returning.

        Raises:
            ScraperConfigError: If the selector does not parse — a bug in
                the scraper, not a change in the site.
        """
        try:
            raw = selector.query(self)
        except Exception as e:
            # A selector that doesn't parse is a bug in the scraper, not
            # a change in the website — never report it as structural.
            raise ScraperConfigError(
                f"Invalid {selector.label} selector {selector.value!r} for "
                f"'{description}' (url: {self._request_url}): {e}"
            ) from e

        # A nodeset XPath (//a/@href) returns a list; a scalar XPath
        # (string()/count()/concat()/normalize-space()/boolean()/…) returns a
        # bare value — a str subclass, float, or bool — not a list. Wrap the
        # scalar so it counts as one result; iterating a bare str would count
        # its characters (a 2+ digit count() would report len(str) results and
        # spuriously trip the count check).
        results = raw if isinstance(raw, list) else [raw]
        typed_results: list[Any] = (
            [r for r in results if isinstance(r, str)]
            if strings
            else [
                PageElement(r, self._request_url)
                for r in results
                if isinstance(r, HtmlElement)
            ]
        )

        observer = get_active_observer()
        query = None
        if observer is not None:
            query = observer.record_query(
                selector=selector.value,
                selector_type=selector.grammar,
                description=description,
                results=typed_results,
                expected_min=min_count,
                expected_max=max_count,
                parent_element=self._element,
            )

        self._enforce_count(
            selector,
            description,
            len(typed_results),
            min_count,
            max_count,
            is_element_query=not strings,
            query=query,
        )
        return typed_results

    def _enforce_count(
        self,
        selector: Selector,
        description: str,
        actual_count: int,
        min_count: int,
        max_count: int | None,
        *,
        is_element_query: bool = True,
        query: SelectorQuery | None = None,
    ) -> None:
        """Check a match count against the caller's bounds.

        Args:
            selector: The selector that produced the count.
            description: What the caller was selecting.
            actual_count: How many results it matched.
            min_count: Fewest results the caller will accept.
            max_count: Most it will accept, or ``None`` for unlimited.
            is_element_query: Whether the results were elements rather
                than strings.
            query: The observer query that produced the count, if one
                was recorded; the exception carries it.

        Raises:
            HTMLStructuralAssumptionException: If the count is out of
                bounds.
        """
        if actual_count < min_count or (
            max_count is not None and actual_count > max_count
        ):
            raise HTMLStructuralAssumptionException(
                selector=selector.value,
                selector_type=selector.grammar,
                description=description,
                expected_min=min_count,
                expected_max=max_count,
                actual_count=actual_count,
                request_url=self._request_url,
                is_element_query=is_element_query,
                query=query,
            )

    def query(
        self,
        selector: Selector,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
    ) -> list[PageElement]:
        """Query elements by selector, dispatching on its grammar.

        Runs the count-validated engine in ``selector.grammar``. The caller
        wraps the selector in
        ``Selector.XPath``/``Selector.CSS``, so the grammar is explicit — no
        prefix heuristic to guess it back, and no bare string can slip in.

        Args:
            selector: ``Selector.XPath``/``Selector.CSS`` to execute.
            description: Human-readable description of what's being selected.
            min_count: Minimum number of elements expected (default: 1).
            max_count: Maximum number of elements expected (None = unlimited).

        Returns:
            List of matching PageElement instances. A count outside the
            bounds raises :class:`HTMLStructuralAssumptionException`
            instead.
        """
        return self._checked(selector, description, min_count, max_count)

    def query_strings(
        self,
        selector: XPath,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
    ) -> list[str]:
        """Query string values by XPath selector.

        Only XPath can yield strings, so this takes a ``Selector.XPath`` —
        a CSS selector is a type error rather than a query that matches nothing.

        Args:
            selector: ``Selector.XPath`` returning strings (text nodes, attributes).
            description: Human-readable description of what's being selected.
            min_count: Minimum number of strings expected (default: 1).
            max_count: Maximum number of strings expected (None = unlimited).

        Returns:
            List of matching string values. A count outside the bounds
            raises :class:`HTMLStructuralAssumptionException` instead.
        """
        return self._checked(
            selector, description, min_count, max_count, strings=True
        )

    def text_content(self) -> str:
        """Extract the visible text content.

        Returns:
            Visible text content of the element and its descendants.
        """
        return self._element.text_content()

    def get_attribute(self, name: str) -> str | None:
        """Extract an attribute value.

        Args:
            name: Name of the attribute.

        Returns:
            Value of the attribute, or None if it doesn't exist.
        """
        return self._element.get(name)

    def inner_html(self) -> str:
        """Get the inner HTML content.

        Returns:
            Inner HTML content of the element as a string.
        """
        elem = self._element

        # elem.text is the leading text node before the first child; lxml
        # keeps it off the children list, so serialize it separately or it
        # vanishes ("<td>Case No. <a>123</a></td>" would lose "Case No. ").
        leading = elem.text or ""
        inner = leading + "".join(
            html.tostring(child, encoding="unicode") for child in elem
        )
        return inner

    def tag_name(self) -> str:
        """Get the element's tag name.

        Returns:
            Tag name as a lowercase string (e.g., "div", "a", "form").
        """
        # An HtmlElement's tag is always a str (lxml types it as the wider
        # str | bytes | QName union shared with raw XML nodes).
        return cast("str", self._element.tag).lower()

    @staticmethod
    def _option_value(option: PageElement) -> str:
        """The value an <option> submits: value attribute, else label text.

        The attribute wins even when empty — value="" is how placeholder
        options ("All case types") request an empty filter.

        Args:
            option: The ``<option>`` element to read.

        Returns:
            Its ``value`` attribute, or its label text when it has none.
        """
        value = option.get_attribute("value")
        if value is not None:
            return value
        return option.text_content()

    def find_form(
        self,
        selector: Selector,
        description: str,
    ) -> Form:
        """Find a form by selector.

        Args:
            selector: ``Selector.XPath``/``Selector.CSS`` locating the form.
            description: Human-readable description of the form.

        Returns:
            Form value object with action, method, and fields. A selector
            matching anything other than exactly one element raises
            :class:`HTMLStructuralAssumptionException` instead.
        """
        # A form selector must match exactly one element.
        form_elements = self.query(
            selector, description, min_count=1, max_count=1
        )

        form_elem = form_elements[0]

        # Extract form action and method
        action = form_elem.get_attribute("action") or ""
        method = (form_elem.get_attribute("method") or "GET").upper()

        # Resolve action URL against base URL
        if action:
            action = urljoin(self._request_url, action)
        else:
            action = self._request_url

        # Extract form fields
        fields: list[FormField] = []

        # Collect every submittable control in ONE document-order pass. A
        # browser submits fields in document order regardless of tag, so the
        # union XPath (which preserves document order across tags) keeps the
        # reconstructed request's field order matching the browser — querying
        # inputs/buttons, then selects, then textareas separately would group
        # by tag and reorder a <textarea>/<select> that sits among inputs.
        #
        # The submittability filters live in the XPath, not a Python loop: a
        # control submits only when it carries a non-empty name (`@name != ''`)
        # and is not disabled (`_ENABLED` — disabled controls are barred from
        # submission and must not be filled on the Playwright replay path).
        # Encoding both predicates per tag means the union yields only the
        # controls a browser would send, so the loop never re-tests them. The
        # one exception is an unnamed input/button: it sends nothing, but as a
        # submit control it can still be the form's default submitter, so it
        # is kept for the loop to sort out.
        control_elements = form_elem.checked_xpath(
            f".//input{_ENABLED} | "
            f".//button{_ENABLED} | "
            f".//select[@name != '']{_ENABLED} | "
            f".//textarea[@name != '']{_ENABLED}",
            "form controls",
            min_count=0,
        )

        for elem in control_elements:
            tag = elem.tag_name()
            if tag in ("input", "button"):
                self._collect_input_or_button(elem, fields)
            elif tag == "select":
                self._collect_select(elem, fields)
            else:  # textarea
                self._collect_textarea(elem, fields)

        # What else a submit_selector could name: any element carrying an
        # attribute it resolves by, less the disabled controls (they never
        # submit) and the submit controls, which are fields above.
        other_elements = tuple(
            ElementAttrs(
                elem.get_attribute("id"),
                elem.get_attribute("name"),
                elem.get_attribute("value"),
            )
            for elem in form_elem.checked_xpath(
                ".//*[@id or @name or @value]"
                "[not(self::input or self::button or self::select"
                f" or self::textarea) or self::*{_ENABLED}]",
                "other form elements",
                min_count=0,
            )
            if not self._is_submit_control(elem)
        )

        return Form(
            action=action,
            method=method,
            fields=fields,
            selector=selector,
            other_elements=other_elements,
        )

    @staticmethod
    def _is_submit_control(elem: PageElement) -> bool:
        """Whether ``elem`` is a submit button or an image button.

        Args:
            elem: The element to test.

        Returns:
            Whether it submits its form as a submitter.
        """
        tag = elem.tag_name()
        if tag == "button":
            return (elem.get_attribute("type") or "submit").lower() == "submit"
        return tag == "input" and (
            (elem.get_attribute("type") or "").lower() in ("submit", "image")
        )

    def _collect_input_or_button(
        self, elem: PageElement, fields: list[FormField]
    ) -> None:
        """Append the field for one ``<input>``/``<button>`` if it submits.

        An unnamed one is kept only if it is a submit/image control.
        """
        name = elem.get_attribute("name") or ""
        value = elem.get_attribute("value")
        element_id = elem.get_attribute("id")

        if elem.tag_name() == "button":
            # A <button> without a type attribute is a submit button.
            # type=button/reset never contribute to form submission.
            button_type = (elem.get_attribute("type") or "submit").lower()
            if button_type != "submit":
                return
            fields.append(
                FormField(
                    name=name,
                    field_type="submit",
                    value=value,
                    element_id=element_id,
                )
            )
            return

        field_type = (elem.get_attribute("type") or "text").lower()

        # Per HTML spec, reset and push buttons never submit.
        if field_type in ("reset", "button"):
            return
        if not name and field_type not in ("submit", "image"):
            return

        # Per HTML spec, unchecked radios/checkboxes contribute nothing to
        # form submission; they are kept, unchecked, so an override can
        # check them where they sit.
        checked = (
            field_type not in ("radio", "checkbox")
            or elem.get_attribute("checked") is not None
        )

        # A checkbox/radio without an explicit value submits as "on".
        if field_type in ("checkbox", "radio") and value is None:
            value = "on"

        fields.append(
            FormField(
                name=name,
                field_type=field_type,
                value=value,
                element_id=element_id,
                checked=checked,
            )
        )

    def _collect_select(
        self, elem: PageElement, fields: list[FormField]
    ) -> None:
        """Append the field(s) for one ``<select>`` if it submits."""
        name = elem.get_attribute("name")
        assert name, (
            "find_form's union XPath restricts controls to [@name != '']"
        )

        options = elem.checked_xpath(
            ".//option", "select options", min_count=0
        )
        # Per HTML spec an option's value is its value attribute when present —
        # including value="" (placeholder "All" options) — and its label text
        # only when the attribute is absent.
        option_values = [self._option_value(opt) for opt in options]

        selected_options = elem.checked_xpath(
            ".//option[@selected]", "selected option", min_count=0
        )

        if elem.get_attribute("multiple") is not None:
            # A multi-select submits one pair per selected option and nothing
            # when none are selected (no first-option default). Every option
            # is kept, so an override can select it where it sits.
            select = len(fields)
            for option, option_value in zip(options, option_values):
                fields.append(
                    FormField(
                        name=name,
                        field_type="select-multiple",
                        value=option_value,
                        options=option_values,
                        checked=option.get_attribute("selected") is not None,
                        select=select,
                    )
                )
            return

        if selected_options:
            value = self._option_value(selected_options[0])
        elif options:
            value = option_values[0]
        else:
            value = None

        fields.append(
            FormField(
                name=name,
                field_type="select",
                value=value,
                options=option_values,
            )
        )

    def _collect_textarea(
        self, elem: PageElement, fields: list[FormField]
    ) -> None:
        """Append the field for one ``<textarea>`` if it submits."""
        name = elem.get_attribute("name")
        assert name, (
            "find_form's union XPath restricts controls to [@name != '']"
        )
        fields.append(
            FormField(
                name=name, field_type="textarea", value=elem.text_content()
            )
        )

    def find_links(
        self,
        selector: Selector,
        description: str,
        min_count: int = 1,
        max_count: int | None = None,
    ) -> list[Link]:
        """Find links matching a selector.

        Args:
            selector: ``Selector.XPath``/``Selector.CSS`` locating <a> elements.
            description: Human-readable description of the links.
            min_count: Minimum number of links expected (default: 1).
            max_count: Maximum number of links expected (None = unlimited).

        Returns:
            List of Link value objects with resolved URLs and text.

        Raises:
            HTMLStructuralAssumptionException: If count doesn't match expectations.
        """
        # Check min_count against raw matches (fewer matches than min is
        # already a failure); max_count waits until href-less anchors are
        # filtered below, since only returned links count.
        link_elements = self.query(
            selector, description, min_count, max_count=None
        )

        links: list[Link] = []
        for i, elem in enumerate(link_elements):
            href = elem.get_attribute("href")
            if not href:
                raise HTMLStructuralAssumptionException(
                    selector=selector.value,
                    selector_type=selector.grammar,
                    description=f"{description} missing href",
                    expected_min=min_count,
                    expected_max=max_count,
                    actual_count=len(links),
                    request_url=self._request_url,
                )

            # Resolve URL against base URL
            url = urljoin(self._request_url, href)
            text = elem.text_content().strip()

            # A unique selector for this specific link, positional in the
            # matched element's own grammar (Selector.nth wraps it). The index
            # counts all matched elements (pre-href-filter) so replay selects
            # the same node the parse saw.
            links.append(
                Link(
                    url=url,
                    text=text,
                    selector=selector.nth(i + 1),
                )
            )

        # Validate the bounds against the links actually returned: a page
        # that swaps real anchors for href-less JS handlers must fail the
        # structural contract, not silently return fewer links.
        self._enforce_count(
            selector, description, len(links), min_count, max_count
        )

        return links

    def cssselect(self, expr: str, /) -> Sequence[ElementQuery]:
        """Every element matching the CSS selector ``expr``, unchecked.

        Half of the :class:`~jkent.common.selectors.ElementQuery` surface a
        :class:`~jkent.common.selectors.CSS` selector dispatches into. Raw:
        no count validation and no observer record, so scrapers want
        ``query``/``checked_css`` instead. Explicit rather than left to
        ``__getattr__`` below, which would type the result as ``Any``.

        Args:
            expr: The CSS selector to run against this element.

        Returns:
            Every matching element, in document order.
        """
        return self._element.cssselect(expr)

    def xpath(self, expr: str, /) -> QueryResult:
        """``expr`` evaluated against this element, unchecked.

        The other half of :class:`~jkent.common.selectors.ElementQuery`. A
        node-set comes back as a list; a scalar XPath (``count()``,
        ``string()``, …) as a bare value. Same caveat as :meth:`cssselect`:
        raw, so scrapers want ``query_strings``/``checked_xpath``.

        Args:
            expr: The XPath expression to evaluate.

        Returns:
            A list for a node-set, or the scalar the expression computed.
        """
        return self._element.xpath(expr)

    def __getattr__(self, name: str) -> Any:
        """Delegate all other attributes to the wrapped element.

        This lets PageElement stand in for the raw HtmlElement for any
        attribute the explicit methods above don't cover.

        Args:
            name: The attribute asked for.

        Returns:
            That attribute of the wrapped element.
        """
        return getattr(self._element, name)
