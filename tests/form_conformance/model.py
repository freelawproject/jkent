"""The generated form model: controls, a whole ``FormCase``, and rendering.

A :class:`FormCase` is the single source a Hypothesis example produces. From it
the rig derives everything the transports and the oracle consume:

* ``rendered_html`` — the form exactly as a server would send it. This is what
  the Playwright transports stage into a tab and what the HTTP transport parses
  via ``find_form`` to reconstruct its request. Extra (non-rendered) fields are
  *not* here — that's the whole point of them.
* ``oracle_html`` — the same form, rewritten by the rig to carry the
  ``data=`` overrides no browser can express natively: surplus list values
  and extra fields become ``<input type=hidden>`` elements appended before
  ``</form>``, in that order, controls a short positional list does not reach are dropped,
  and a missing ``<option>`` is added. A browser submitting this page is the
  oracle. With no such overrides it is just the rendered form, and the oracle
  is a plain browser; with them, the page encodes the rig's reading of
  ``Form.submit``'s documented override rules, so the comparison shows every
  transport applies those rules identically — not that the rules are right.
* ``overrides`` / ``submit_selector`` — the arguments a scraper would pass to
  ``Form.submit(...)``: value edits for the filled text fields and the extra
  fields in ``data=``, and the activated submit button as ``submit_selector``
  alone, so ``Form.submit`` has to pick that button's name/value itself.
* ``native_fills`` / ``native_checks`` / ``native_selects`` /
  ``submit_selector`` — the high-level actions the oracle browser performs
  (type into a field, check or uncheck a box, pick select options, click the
  chosen submit) so its submission expresses the *same intent*
  as the transports' request.

Equivalence is kept airtight by construction (see the per-kind notes below):
by default checkbox/radio/select state lives in the *rendered* markup
(document order, no override) so ordering matches a browser; only
genuinely-empty text fields are "filled" via an override that replaces an
existing key in place. Where a divergence is expected by design (extra
fields, non-first submit buttons, group overrides) the differential tests
target it deliberately.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from html import escape
from typing import Literal

from jkent.data_types import FieldResolver, FieldValue, Selector

#: Every control kind a generated form can carry.
Kind = Literal[
    "text",
    "textarea",
    "hidden",
    "select",
    "multiselect",
    "checkboxes",
    "radios",
    "submit",
    "link",
    "disabled_text",
    "disabled_checkbox",
]

#: How a control's ``type`` attribute is spelled (see :attr:`Control.type_case`).
TypeCase = Literal["lower", "upper", "title"]

# Control kinds.
TEXT: Kind = "text"
TEXTAREA: Kind = "textarea"
HIDDEN: Kind = "hidden"
SELECT: Kind = "select"
MULTISELECT: Kind = "multiselect"
CHECKBOXES: Kind = "checkboxes"
RADIOS: Kind = "radios"
SUBMIT: Kind = "submit"
# A link that submits the form from its click handler, as an ASP.NET
# ``LinkButton`` does: not a submit control, so it sends no pair of its own.
LINK: Kind = "link"
# Disabled variants — rendered with a submit-worthy value/checked state, but a
# browser never submits a disabled control. ``find_form``'s union XPath filters
# them out; these assert it stays in lockstep with the oracle, which omits
# them too.
DISABLED_TEXT: Kind = "disabled_text"
DISABLED_CHECKBOX: Kind = "disabled_checkbox"


@dataclass(frozen=True)
class Control:
    """One generated form control.

    Attributes:
        kind: One of the ``*`` constants above.
        name: The control's ``name``, rendered HTML-escaped (the oracle
            addresses controls by ``elem_id``, never by name).
        elem_id: Stable DOM id (``c0``, ``c1`` …) for submit_selector targeting.
        value: Rendered initial value (text/hidden/textarea) or, when ``fill``
            is set, the value to type into an otherwise-empty field.
        fill: Text/textarea only — render empty and type ``value`` (a real
            "fill" action mirrored by both the transport override and the
            oracle's native typing).
        options: All option/checkbox/radio values for group kinds.
        chosen: Which of ``options`` are rendered selected/checked. Group state
            is encoded in the markup (not via overrides) so it submits in
            document order, matching a browser.
        label: Submit button value.
        activated: Whether this submit button (or link) is the one
            clicked/submitted.
        submit_as_input: SUBMIT only — render as ``<input type="submit">``
            instead of ``<button type="submit">``. An input submit only
            captures an id for submit_selector matching if ``find_form``
            records it, so this exercises that path (``<button>`` always did).
        submit_typeless: SUBMIT only — render as a ``<button>`` with no
            ``type`` attribute, which is a submit button all the same.
        submit_as_image: SUBMIT only — render as ``<input type="image">``.
            As the submitter it sends ``name.x``/``name.y`` (bare ``x``/``y``
            unnamed), never ``name=value``.
        type_case: How the ``type`` attribute is spelled. HTML types are
            case-insensitive, so ``type="Checkbox"`` is a checkbox; legacy
            markup spells them every which way.
        readonly: Text/textarea only — render ``readonly``. A read-only
            control still submits its rendered value; only a never-filled
            one is drawn readonly (nobody can type into it).
    """

    kind: Kind
    name: str
    elem_id: str
    value: str = ""
    fill: bool = False
    options: tuple[str, ...] = ()
    chosen: tuple[str, ...] = ()
    label: str = ""
    activated: bool = False
    submit_as_input: bool = False
    submit_typeless: bool = False
    submit_as_image: bool = False
    type_case: TypeCase = "lower"
    readonly: bool = False

    # --- rendering --------------------------------------------------------

    def _type(self, typ: str) -> str:
        """``typ`` spelled per :attr:`type_case`."""
        if self.type_case == "upper":
            return typ.upper()
        if self.type_case == "title":
            return typ.title()
        return typ

    def render(self) -> str:
        """Render this control to an HTML fragment (rendered == oracle here)."""
        i = self.elem_id
        n = _attr(self.name)
        if self.kind in (TEXT, HIDDEN, DISABLED_TEXT):
            typ = self._type("hidden" if self.kind == HIDDEN else "text")
            dis = " disabled" if self.kind == DISABLED_TEXT else ""
            dis += " readonly" if self.readonly else ""
            val = "" if self.fill else self.value
            return (
                f'<input id="{i}" type="{typ}" name="{n}" '
                f'value="{_attr(val)}"{dis}>'
            )
        if self.kind == TEXTAREA:
            body = "" if self.fill else escape(self.value)
            ro = " readonly" if self.readonly else ""
            return f'<textarea id="{i}" name="{n}"{ro}>{body}</textarea>'
        if self.kind in (SELECT, MULTISELECT):
            multiple = " multiple" if self.kind == MULTISELECT else ""
            opts = "".join(
                f'<option value="{_attr(o)}"'
                f"{' selected' if o in self.chosen else ''}>"
                f"{escape(o)}</option>"
                for o in self.options
            )
            return f'<select id="{i}" name="{n}"{multiple}>{opts}</select>'
        if self.kind in (CHECKBOXES, RADIOS):
            typ = self._type(
                "checkbox" if self.kind == CHECKBOXES else "radio"
            )
            boxes = "".join(
                f'<input id="{i}_{j}" type="{typ}" name="{n}" '
                f'value="{_attr(o)}"'
                f"{' checked' if o in self.chosen else ''}>"
                for j, o in enumerate(self.options)
            )
            return boxes
        if self.kind == DISABLED_CHECKBOX:
            # Rendered checked + disabled: a browser submits nothing.
            return (
                f'<input id="{i}" type="checkbox" name="{n}" '
                f'value="{_attr(self.value)}" checked disabled>'
            )
        if self.kind == LINK:
            return (
                f'<a id="{i}" href="#" onclick="HTMLFormElement.prototype'
                f".submit.call(this.closest('form')); return false;\">"
                f"{escape(self.label) or 'go'}</a>"
            )
        if self.kind == SUBMIT:
            if self.submit_as_image:
                return (
                    f'<input id="{i}" type="{self._type("image")}" '
                    f'name="{n}" value="{_attr(self.label)}" alt="go">'
                )
            typ = self._type("submit")
            if self.submit_as_input:
                return (
                    f'<input id="{i}" type="{typ}" name="{n}" '
                    f'value="{_attr(self.label)}">'
                )
            typ_attr = "" if self.submit_typeless else f' type="{typ}"'
            return (
                f'<button id="{i}"{typ_attr} name="{n}" '
                f'value="{_attr(self.label)}">{escape(self.label) or "go"}'
                "</button>"
            )
        raise AssertionError(f"unknown control kind: {self.kind}")

    # --- request overrides + oracle actions -------------------------------

    def override(self) -> dict[str, str]:
        """This control's contribution to ``Form.submit(data=...)``.

        Only filled text/textarea fields add an override; disabled controls
        contribute nothing. The activated submit button contributes nothing
        either: a scraper names it by ``submit_selector`` only, and passing its
        pair here would mask a wrong pick among same-named buttons. A
        radio/checkbox group's override is ``FormCase.group_overrides``, a
        select's is ``FormCase.select_overrides``.
        """
        if self.kind in (TEXT, TEXTAREA) and self.fill:
            return {self.name: self.value}
        return {}

    def native_fill(self) -> tuple[str, str] | None:
        """A ``(selector, value)`` the oracle types natively, or ``None``.

        Targeted by ``#id`` (not ``[name=]``) so a control sharing its name with
        another is still addressed unambiguously.
        """
        if self.kind in (TEXT, TEXTAREA) and self.fill:
            return (f"#{self.elem_id}", self.value)
        return None


@dataclass(frozen=True)
class Fieldset:
    """A ``<fieldset disabled>`` around a contiguous run of controls.

    Each tuple holds ``elem_id`` values, and the three runs sit one after
    another in the form: ``legend`` inside the fieldset's first
    ``<legend>``, ``second_legend`` inside a second ``<legend>``, then
    ``body`` bare. A control in the first legend is not disabled; every
    other one is, and a browser submits none of them. ``second_legend`` is
    empty whenever ``legend`` is, or it would be the first.
    """

    legend: tuple[str, ...] = ()
    second_legend: tuple[str, ...] = ()
    body: tuple[str, ...] = ()

    @property
    def disabled(self) -> frozenset[str]:
        """``elem_id`` of every control the fieldset disables."""
        return frozenset((*self.second_legend, *self.body))

    def segment(self, elem_id: str) -> str:
        """Which run ``elem_id`` sits in, ``"out"`` outside the fieldset."""
        for label, ids in (
            ("legend", self.legend),
            ("second_legend", self.second_legend),
            ("body", self.body),
        ):
            if elem_id in ids:
                return label
        return "out"


@dataclass(frozen=True)
class FormCase:
    """A whole generated form plus the chosen submission."""

    method: Literal["GET", "POST"]
    controls: tuple[Control, ...]
    extras: tuple[
        tuple[str, str], ...
    ] = ()  # non-rendered fields (name,value)
    # Positional ``Form.submit(data=)`` overrides for a repeated (same-named)
    # control group: ``name -> (value-or-None, …)`` aligned to the same-named
    # controls in document order. A ``None`` keeps that control's rendered
    # default (the oracle leaves it untouched); a value replaces it (the oracle
    # types it into that control by id, or selects it when the control is a
    # ``<select>``). Exercises the list-fill path where one name maps to
    # several distinct elements.
    #
    # The list need not match the cluster's length, and the two ragged cases
    # are where the transports have most room to disagree:
    #
    # * more values than controls — the surplus is submitted all the same
    #   (``field_data`` carries every repeat), so the oracle materialises each
    #   one as a trailing hidden input, as it does for ``extras``.
    # * more controls than values — ``Form.submit`` replaced the defaults
    #   wholesale, so the unreached controls submit nothing at all. The oracle
    #   therefore omits them: the browser transports disable them, and a
    #   disabled control and an absent one submit the same (nothing).
    list_overrides: tuple[tuple[str, tuple[str | None, ...]], ...] = ()
    # ``Form.submit(data=)`` overrides for a radio/checkbox group:
    # ``name -> value`` (scalar) or ``name -> (value, …)`` (list, possibly
    # empty, in any order). The group submits exactly these values: the
    # oracle checks the boxes carrying them, unchecks the rest, and sends a
    # value no box carries as a real hidden input, as it does for
    # ``extras``. The checked boxes submit in document order, where they
    # sit, whatever order the override lists them in.
    group_overrides: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    # ``Form.submit(data=)`` overrides for a ``<select>`` (scalar or list, as
    # above). The oracle selects exactly these options, which submit in
    # option order at the select; a value no option carries is first added
    # to the select as a real ``<option>``, as the Playwright fill path
    # injects one.
    select_overrides: tuple[tuple[str, str | tuple[str, ...]], ...] = ()
    # Scalar ``Form.submit(data=)`` overrides for a repeated (same-named)
    # text/hidden/textarea cluster: ``name -> value``. ``Form.submit``
    # replaces the cluster's defaults with the one value, so the name is
    # submitted once: the oracle renders the first control with the value
    # and drops the rest, as the browser transports must disable them.
    scalar_overrides: tuple[tuple[str, str], ...] = ()
    # Whether ``Form.submit`` is told which control submits. Without a
    # ``submit_selector`` both sides fall back to the form's first submit
    # control, as a browser's implicit submission does.
    explicit_submitter: bool = True
    # Render the form ``display:none``: in the DOM, never visible, as a
    # postback/download form carrying only data is. A browser submits it
    # all the same (the oracle through ``requestSubmit``, as nothing in it
    # can be clicked).
    form_hidden: bool = False
    # A ``<fieldset disabled>`` around some of the controls.
    fieldset: Fieldset | None = None
    # Submit as an ASP.NET ``__doPostBack`` does: ``__EVENTTARGET`` set
    # through ``data=`` and no ``submit_selector``, then a bare
    # ``form.submit()``, which sends no submit control's pair.
    postback: bool = False
    # Pass each ``data=`` override as a resolver returning it, so it reaches
    # the request through ``Request.resolve_deferred_fields``. A positional
    # list carrying ``None`` stays as it is: a resolver returns only
    # strings.
    deferred: bool = False

    FORM_ID = "f"

    @property
    def activated_submit(self) -> Control | None:
        for c in self.controls:
            if c.kind in (SUBMIT, LINK) and c.activated:
                return c
        return None

    @property
    def has_submit(self) -> bool:
        """Whether the form renders anything that submits it when clicked."""
        return any(c.kind in (SUBMIT, LINK) for c in self.controls)

    @property
    def submitter(self) -> Control:
        """The submit control the oracle activates."""
        sub = self.activated_submit
        if sub is not None:
            return sub
        # Fall back to the first submit button.
        for c in self.controls:
            if c.kind == SUBMIT:
                return c
        raise AssertionError("FormCase has no submit button")

    @property
    def submit_selector(self) -> str:
        return f"#{self.submitter.elem_id}"

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """The click-coordinate keys the submitter sends, if it is an image.

        A real click sends where the image was hit; ``requestSubmit`` and the
        HTTP transport send ``0``/``0``. Only the names are the form's to
        decide.
        """
        if not self.has_submit or self.postback:
            return ()
        sub = self.submitter
        if not sub.submit_as_image:
            return ()
        prefix = f"{sub.name}." if sub.name else ""
        return (f"{prefix}x", f"{prefix}y")

    def _form_open(self, action: str) -> str:
        style = ' style="display:none"' if self.form_hidden else ""
        return (
            f'<form id="{self.FORM_ID}" method="{self.method.lower()}" '
            f'action="{_attr(action)}"{style}>'
        )

    def _render(self, controls: list[Control] | tuple[Control, ...]) -> str:
        """``controls`` rendered in order, the fieldset's runs wrapped."""
        fieldset = self.fieldset
        if fieldset is None:
            return "".join(c.render() for c in controls)
        parts: list[str] = []
        previous = "out"
        for c in [*controls, None]:
            segment = "out" if c is None else fieldset.segment(c.elem_id)
            if segment != previous:
                if previous in ("legend", "second_legend"):
                    parts.append("</legend>")
                if previous != "out" and segment == "out":
                    parts.append("</fieldset>")
                if previous == "out" and segment != "out":
                    parts.append("<fieldset disabled>")
                if segment in ("legend", "second_legend"):
                    parts.append("<legend>")
                previous = segment
            if c is not None:
                parts.append(c.render())
        return "".join(parts)

    def rendered_html(self, action: str) -> str:
        """The form as a server sends it (no extra fields)."""
        body = self._render(self.controls)
        return _page(self._form_open(action) + body + "</form>")

    def oracle_html(self, action: str) -> str:
        """The form the oracle browser submits, with the overrides applied.

        Override values with no control to take them become hidden inputs
        after the rendered controls, where ``Form.submit`` places them:
        surplus values of rendered names first, in the order of their
        names' first controls, then extras, the names no control carries.
        """
        body = self._render(self._oracle_controls())
        first: dict[str, int] = {}
        for i, c in enumerate(self.controls):
            first.setdefault(c.name, i)
        hidden = [
            *sorted(
                [
                    *self._surplus_list_values(),
                    *self._unmatched_group_values(),
                ],
                key=lambda pair: first[pair[0]],
            ),
            *self.extras,
        ]
        body += "".join(
            f'<input type="hidden" name="{_attr(n)}" value="{_attr(v)}">'
            for n, v in hidden
        )
        return _page(self._form_open(action) + body + "</form>")

    def _group(self, name: str) -> list[Control]:
        """The controls of an overridden group or select, in document order.

        A group can be split around other fields, or a ``<select
        multiple>`` repeated under one name: each is one control here.
        """
        return [c for c in self.controls if c.name == name]

    def _members(self, name: str) -> list[Control]:
        """Every enabled control sharing ``name``, in document order."""
        disabled = self.fieldset.disabled if self.fieldset else frozenset()
        return [
            c
            for c in self.controls
            if c.name == name and c.elem_id not in disabled
        ]

    def _resolved_list(
        self, name: str, values: tuple[str | None, ...]
    ) -> list[tuple[Control | None, str | None]]:
        """What a positional override submits, position by position.

        Each entry pairs the control at that position (``None`` past the end
        of the cluster: a surplus value, which submits as a hidden input) with
        the value to put there (``None``: keep the control's rendered
        default). A ``None`` past the end of the cluster has no default to
        keep and is dropped entirely, as ``_merge_override`` drops it.
        """
        members = self._members(name)
        out: list[tuple[Control | None, str | None]] = []
        for i, value in enumerate(values):
            member = members[i] if i < len(members) else None
            if member is None and value is None:
                continue
            out.append((member, value))
        return out

    def _unreached_members(self) -> set[str]:
        """``elem_id`` of every control a positional override does not reach."""
        return {
            member.elem_id
            for name, values in self.list_overrides
            for member in self._members(name)[len(values) :]
        }

    def _surplus_list_values(self) -> list[tuple[str, str]]:
        """Override values past the end of their cluster, as (name, value)."""
        return [
            (name, value)
            for name, values in self.list_overrides
            for member, value in self._resolved_list(name, values)
            if member is None and value is not None
        ]

    @staticmethod
    def _wanted(value: str | tuple[str, ...]) -> tuple[str, ...]:
        return (value,) if isinstance(value, str) else value

    def _unmatched_group_values(self) -> list[tuple[str, str]]:
        """Group-override values no rendered box takes, as (name, value).

        Each value takes one box carrying it, so a value given more often
        than boxes carry it is left over that many times.
        """
        out: list[tuple[str, str]] = []
        for name, value in self.group_overrides:
            boxes = [o for c in self._group(name) for o in c.options]
            for v in self._wanted(value):
                if v in boxes:
                    boxes.remove(v)
                else:
                    out.append((name, v))
        return out

    def overrides(
        self,
    ) -> dict[str | Selector, str | list[str | None] | FieldResolver]:
        """The ``data=`` dict for ``Form.submit`` (fills, overrides, extras).

        Under :attr:`deferred`, each value a resolver can return is one.
        """
        data = self._concrete_overrides()
        if not self.deferred:
            return dict(data)
        return {
            name: value
            if isinstance(value, list) and None in value
            else _resolver(value)
            for name, value in data.items()
        }

    def _concrete_overrides(
        self,
    ) -> dict[str | Selector, str | list[str | None]]:
        """The ``data=`` overrides, as the values themselves."""
        data: dict[str | Selector, str | list[str | None]] = {}
        for c in self.controls:
            for name, value in c.override().items():
                data[name] = value
        # Positional list overrides for a same-named group (None entries kept so
        # Form.submit resolves them to that control's rendered default).
        for name, values in self.list_overrides:
            data[name] = list(values)
        for name, scalar in self.scalar_overrides:
            data[name] = scalar
        for name, group_value in (
            *self.group_overrides,
            *self.select_overrides,
        ):
            if isinstance(group_value, str):
                data[name] = group_value
            else:
                data[name] = list[str | None](group_value)
        # Extras last so new keys append after the rendered defaults, matching
        # the oracle's trailing hidden inputs.
        for n, v in self.extras:
            data[n] = v
        return data

    def _oracle_controls(self) -> list[Control]:
        """The controls the oracle renders.

        These adjustments are the rig's own implementation of the override
        rules, not something a browser decides: a transport that agrees
        with them agrees with the rig, and the browser only encodes the
        result. Three adjustments: an overridden select is given an ``<option>`` for
        every override value it lacks (appended, as the fill path does), a
        control a positional override never reaches is dropped (it submits
        nothing; see :attr:`list_overrides`), and a scalar-overridden cluster
        keeps only its first control, carrying the value (see
        :attr:`scalar_overrides`).
        """
        overrides = self._select_shares()
        positional = self._positional_select_values()
        unreached = self._unreached_members()
        scalars = dict(self.scalar_overrides)
        out: list[Control] = []
        for c in self.controls:
            if c.elem_id in unreached:
                continue
            if c.name in scalars:
                if c.elem_id != self._members(c.name)[0].elem_id:
                    continue
                c = replace(c, value=scalars[c.name], fill=False)
            if c.kind in (SELECT, MULTISELECT):
                wanted = overrides.get(c.elem_id, ())
                if c.elem_id in positional:
                    wanted = (*wanted, positional[c.elem_id])
                extra = tuple(v for v in wanted if v not in c.options)
                if extra:
                    c = replace(c, options=(*c.options, *extra))
            out.append(c)
        return out

    def _positional_select_values(self) -> dict[str, str]:
        """``elem_id -> value`` a positional override puts on a select.

        One value per element: a position addresses exactly one control.
        """
        return {
            member.elem_id: value
            for name, values in self.list_overrides
            for member, value in self._resolved_list(name, values)
            if member is not None
            and value is not None
            and member.kind in (SELECT, MULTISELECT)
        }

    def _select_shares(self) -> dict[str, tuple[str, ...]]:
        """``elem_id -> values`` a select override puts on each select.

        Selects sharing a name split the override: each value goes to a
        select rendering it selected if one does, else to the first whose
        options carry it, and the first select also takes what no select
        carries, which it is given options for.
        """
        out: dict[str, tuple[str, ...]] = {}
        for name, value in self.select_overrides:
            group = self._group(name)
            left = list(dict.fromkeys(self._wanted(value)))
            for c in group:
                out[c.elem_id] = ()
            for rendered in (True, False):
                for c in group:
                    for o in c.options:
                        if (o in c.chosen) == rendered and o in left:
                            left.remove(o)
                            out[c.elem_id] = (*out[c.elem_id], o)
            first = group[0].elem_id
            out[first] = (*out[first], *left)
        return out

    def native_selects(self) -> list[tuple[str, list[str]]]:
        """``(selector, values)`` the oracle selects, one per overridden select.

        An empty list deselects everything (a multi-select only).
        """
        return [
            (f"#{elem_id}", list(values))
            for elem_id, values in self._select_shares().items()
        ] + [
            (f"#{elem_id}", [value])
            for elem_id, value in self._positional_select_values().items()
        ]

    def native_checks(self) -> list[tuple[str, Kind, bool]]:
        """``(selector, kind, checked)`` for every box in an overridden group.

        Each value the override submits checks one box carrying it, the
        first in document order not yet checked, so a value given once
        checks one of two boxes carrying it; the rest are unchecked. Boxes
        of groups without an override are left as rendered.
        """
        out: list[tuple[str, Kind, bool]] = []
        for name, value in self.group_overrides:
            wanted = list(self._wanted(value))
            for group in self._group(name):
                for j, option in enumerate(group.options):
                    checked = option in wanted
                    if checked:
                        wanted.remove(option)
                    out.append((f"#{group.elem_id}_{j}", group.kind, checked))
        return out

    def native_fills(self) -> list[tuple[str, str]]:
        """The ``(selector, value)`` pairs the oracle types before submitting."""
        out: list[tuple[str, str]] = []
        for c in self.controls:
            nf = c.native_fill()
            if nf is not None:
                out.append(nf)
        # Each non-None list override is typed into its same-named control by
        # id, in document order; None entries are left at their rendered
        # default, and a select takes its value through ``native_selects``.
        for name, values in self.list_overrides:
            for member, value in self._resolved_list(name, values):
                if member is None or value is None:
                    continue
                if member.kind not in (SELECT, MULTISELECT):
                    out.append((f"#{member.elem_id}", value))
        return out


# --- helpers --------------------------------------------------------------


def _resolver(value: str | list[str | None]) -> FieldResolver:
    """A resolver returning ``value``, which carries no ``None``."""
    result: FieldValue = (
        [v for v in value if v is not None]
        if isinstance(value, list)
        else value
    )

    async def resolve() -> FieldValue:
        return result

    return resolve


def _attr(value: str) -> str:
    """Escape a string for use inside a double-quoted HTML attribute."""
    return escape(value, quote=True)


def _page(form_html: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'></head>"
        f"<body>{form_html}</body></html>"
    )
