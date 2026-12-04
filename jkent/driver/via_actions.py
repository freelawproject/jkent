"""Fire a request's ``via`` on a Playwright page.

The click/submit choreography that turns a stored ``via``
(:class:`~jkent.common.via.ViaLink` / :class:`~jkent.common.via.ViaFormSubmit`)
back into a browser action: wait for the element, fill the form, click/submit,
wait for the navigation. Extracted from ``PlaywrightTransport`` so hosts that
re-stage requests outside a run (an inspector, say) drive the exact same
logic instead of carrying a copy — the form-submit branch priority (explicit
``submit_selector`` → ``requestSubmit(submitter)``; ``__EVENTTARGET`` → bare
``form.submit()``; default submitter, or ``requestSubmit()`` when the form has
none) is load-bearing for ASP.NET-style postbacks
and must not drift between them.

Everything here is page-level: no transport, DB, or worker state.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Literal

from playwright.async_api import (
    Error as PlaywrightError,
)
from playwright.async_api import (
    TimeoutError as PlaywrightTimeoutError,
)

from jkent.common.exceptions import TransientException, TransientKind
from jkent.common.via import ViaFormSubmit, ViaLink

if TYPE_CHECKING:
    from playwright.async_api import ElementHandle, Page

    from jkent.common.via import FieldData


async def execute_via_navigation(
    page: Page,
    via: ViaLink | ViaFormSubmit,
    request_url: str,
    *,
    timeout_ms: float | None = None,
) -> int | None:
    """Click/submit the via element and wait for the resulting navigation.

    Expects a navigation, not a download (the download counterpart lives in
    the transport's archive path). A missing element or a navigation
    timeout/abort raises :class:`TransientException`; ``request_url`` is used
    only in error messages. ``timeout_ms`` bounds the element wait, the
    click and the navigation wait.

    Args:
        page: The live page carrying the via element.
        via: The link or form submit to execute.
        request_url: The request's URL, used only in error messages.
        timeout_ms: Bound for the element wait, click, and navigation
            wait; ``None`` leaves Playwright's defaults in place.

    Returns:
        The navigated document's HTTP status, or ``None`` when Playwright
        surfaces no response (e.g. a same-document navigation).

    Raises:
        ValueError: If ``via`` is neither a link nor a form submit.
        TransientException: If the element is missing, or the navigation
            times out or is aborted.
        Error: The Playwright error, if it is not a navigation abort.
    """
    try:
        if isinstance(via, ViaLink):
            element = await wait_for_required_element(
                page,
                via.selector.for_playwright(),
                request_url,
                timeout_ms=timeout_ms,
            )
            # Strip target=_blank: on Chromium (no open_newwindow pref) it
            # would navigate a new tab, leaking it AND hanging the
            # expect_navigation that's watching this page.
            await element.evaluate("el => el.removeAttribute('target')")
            async with page.expect_navigation(timeout=timeout_ms) as nav_info:
                await element.click(timeout=timeout_ms)
            response = await nav_info.value
            return response.status if response else None
        elif isinstance(via, ViaFormSubmit):
            submit = await prepare_form_submit(
                page, via, request_url, timeout_ms=timeout_ms
            )
            async with page.expect_navigation(timeout=timeout_ms) as nav_info:
                await submit()
            response = await nav_info.value
            return response.status if response else None
        else:
            raise ValueError(
                f"via-navigation requires ViaLink or ViaFormSubmit, "
                f"got {type(via)}"
            )
    except PlaywrightTimeoutError as exc:
        raise TransientException(
            f"Navigation timeout: {request_url}",
            url=request_url,
            kind=TransientKind.NAVIGATION,
        ) from exc
    except PlaywrightError as exc:
        # Firefox reports an aborted load under two distinct codes:
        # NS_ERROR_ABORT, and NS_BINDING_ABORTED ("maybe frame was detached?")
        # when the abort came from the necko binding — e.g. window.stop(), or a
        # competing navigation the page itself started. Both mean "this attempt
        # was cut short", not "this request can never succeed", so both must
        # map to a transient. Matching only NS_ERROR_ABORT let NS_BINDING_ABORTED
        # escape the whole exception taxonomy and land in the worker's generic
        # handler, which marks the request failed with no retry left to spend.
        # Chromium reports the same window.stop() abort as net::ERR_ABORTED.
        msg = str(exc)
        if (
            "NS_ERROR_ABORT" in msg
            or "NS_BINDING_ABORTED" in msg
            or "net::ERR_ABORTED" in msg
        ):
            raise TransientException(
                f"Navigation aborted: {request_url}",
                url=request_url,
                kind=TransientKind.NAVIGATION,
            ) from exc
        raise


#: Submit the form with ``btn`` as its submitter. ``requestSubmit`` puts
#: the button's name/value in the POST — ASP.NET uses it to identify the
#: event source (which row's Select) — but accepts only a real submit
#: button; a submit control ``fill_form_fields`` re-synthesized as a hidden
#: input already carries its name/value as a field, so a bare submit sends
#: the same data.
# ``btn.form`` is null for anything that isn't a form-associated element —
# an ASP.NET ``LinkButton`` renders as an ``<a>``, and is a plausible
# ``submit_selector``. ``closest('form')`` covers those (the submitter was
# found inside the form), and a click is the last resort: better a submit
# that does nothing than a ``TypeError`` surfacing as a bare PlaywrightError,
# which ``execute_via_navigation`` does not map to a transient. The form
# methods are called off the prototype: a control named ``submit`` or
# ``requestSubmit`` shadows the form's own property of that name.
_SUBMIT_WITH = """(btn) => {
    const form = btn.form || btn.closest('form');
    if (!form) {
        btn.click();
    } else if (btn.type === 'submit' || btn.type === 'image') {
        HTMLFormElement.prototype.requestSubmit.call(form, btn);
    } else {
        HTMLFormElement.prototype.submit.call(form);
    }
}"""

#: ``form.requestSubmit()`` and ``form.submit()``, called off the prototype
#: as in ``_SUBMIT_WITH``.
_REQUEST_SUBMIT = (
    "(form) => HTMLFormElement.prototype.requestSubmit.call(form)"
)
_POST_BACK = "(form) => HTMLFormElement.prototype.submit.call(form)"


#: The form's first submit control, as ``Form.submit`` picks one when no
#: ``submit_selector`` is given: a ``<button>`` with no ``type`` is a submit
#: button, and an ``<input type=image>`` submits too. ``:disabled`` rules a
#: control out, as ``find_form`` does: its own ``disabled`` attribute, or a
#: disabled ``<fieldset>`` it sits in outside that fieldset's first
#: ``<legend>``.
_DEFAULT_SUBMITTER = (
    "button:not([type]):not(:disabled), "
    "button[type=submit]:not(:disabled), "
    "input[type=submit]:not(:disabled), "
    "input[type=image]:not(:disabled)"
)


async def prepare_form_submit(
    page: Page,
    via: ViaFormSubmit,
    request_url: str,
    *,
    timeout_ms: float | None = None,
) -> Callable[[], Awaitable[None]]:
    """Fill ``via``'s form and return the action that submits it.

    Shared by the navigation path and the archive-download path, which
    differ only in what they wait for after submitting. The form's
    ``target`` and the submitter's ``formtarget`` are stripped first: a
    new-tab submit leaks a tab and hangs the navigation wait on Chromium.

    Branch priority is load-bearing: an explicit ``submit_selector`` wins
    over ``__EVENTTARGET``, and ``__EVENTTARGET`` counts only when it is
    *set*. The page's hidden ``__EVENTTARGET`` input is harvested into
    ``field_data`` (empty) during form-field collection, so keying on its
    mere presence would route a button submit (e.g. a grid-row Select) to a
    bare ``form.submit()`` with an empty event target — the server then
    re-renders the same page instead of navigating, and the submit control's
    own name/value never goes, which the HTTP transport does send.
    Without a ``submit_selector`` and with ``__EVENTTARGET`` set, it is an
    ASP.NET ``__doPostBack``, which a bare ``form.submit()`` fires. Without
    either, the form's first submit control is the submitter; a form with
    none is submitted through ``requestSubmit()`` with no submitter.

    An explicit ``submit_selector`` picks the first control it matches that
    is not ``:disabled``, as ``Form.submit`` never sees a disabled control.
    One that matches only disabled controls is treated as ``Form.submit``
    treats any selector naming no control it knows: the form's first submit
    control is the submitter. One that matches nothing at all fails.

    Args:
        page: The live page carrying the form.
        via: The form submit to prepare.
        request_url: The request's URL, used only in error messages.
        timeout_ms: Bound for the wait for the form; ``None`` leaves
            Playwright's default in place.

    Returns:
        An awaitable action that submits the filled form.

    Raises:
        TransientException: If the form or an explicit ``submit_selector``
            is missing, or the wait for the form times out.
    """
    # Attached, not visible: a postback/download form is often display:none
    # (or zero-size, holding only hidden inputs), and the HTTP transport
    # posts it all the same. Its fields are filled through JS, which needs
    # no visibility either.
    form = await wait_for_required_element(
        page,
        via.form_selector.for_playwright(),
        request_url,
        timeout_ms=timeout_ms,
        state="attached",
    )
    event_target = any(
        name == "__EVENTTARGET" and value for name, value in via.field_data
    )
    by_button = bool(via.submit_selector) or not event_target
    selector = via.submit_selector or _DEFAULT_SUBMITTER
    # Whether a submitter must be found, or the form may go without one.
    required = bool(via.submit_selector)
    submitter: ElementHandle | None = None
    if by_button:
        # Looked up before the fill, which needs it: the submitter sends its
        # own pair, so it holds a position among its name's values.
        submitter, matched = await _first_enabled(form, selector)
        if submitter is None and matched and required:
            selector, required = _DEFAULT_SUBMITTER, False
            submitter, _ = await _first_enabled(form, selector)
        if submitter is not None:
            await submitter.evaluate(_IMAGE_AS_FIELDS)
    await fill_form_fields(form, via.field_data, submitter=submitter)
    await form.evaluate("el => el.removeAttribute('target')")
    if by_button:
        if submitter is None:
            # The fill may have synthesized the control the selector names.
            submitter, _ = await _first_enabled(form, selector)
        if submitter is None and not required:
            # No submit control at all: the HTTP transport posts the fields
            # alone, as a submit with no submitter does.
            async def submit_alone() -> None:
                await form.evaluate(_REQUEST_SUBMIT)

            return submit_alone
        if submitter is None:
            raise TransientException(
                f"Submit element {selector!r} not found in form "
                f"{via.form_selector}",
                url=request_url,
                kind=TransientKind.INTERACTION,
            )
        # The submitter's own target wins over the form's.
        await submitter.evaluate("el => el.removeAttribute('formtarget')")
        button = submitter

        async def submit() -> None:
            await button.evaluate(_SUBMIT_WITH)

        return submit

    async def post_back() -> None:
        await form.evaluate(_POST_BACK)

    return post_back


async def _first_enabled(
    form: ElementHandle, selector: str
) -> tuple[ElementHandle | None, bool]:
    """The first element ``selector`` matches in ``form`` that is enabled.

    ``:disabled`` is the browser's own rule: the control's ``disabled``
    attribute, or a disabled ``<fieldset>`` around it.

    Args:
        form: The form to search.
        selector: The Playwright selector to match.

    Returns:
        That element, or ``None`` when there is none, and whether the
        selector matched anything at all.
    """
    matches = await form.query_selector_all(selector)
    for element in matches:
        if not await element.evaluate("(el) => el.matches(':disabled')"):
            return element, True
    return None, bool(matches)


#: Stand an image submitter's click point in as fields at its place.
#: ``Form.submit`` posts the button's ``name.x``/``name.y`` (bare ``x``/``y``
#: when it is unnamed) at the button's position, as ``0``/``0`` unless an
#: override changed them, while ``requestSubmit`` always sends the point the
#: button was clicked at, ``0``/``0``. As hidden inputs, the pair is filled
#: like any other field; the button, now an unnamed submit button, still
#: submits the form (with its ``formaction`` and the like) but sends nothing.
_IMAGE_AS_FIELDS = """(btn) => {
    if (btn.type !== "image") {
        return;
    }
    const prefix = btn.name ? `${btn.name}.` : "";
    for (const axis of ["x", "y"]) {
        const input = document.createElement("input");
        input.type = "hidden";
        input.name = prefix + axis;
        input.value = "0";
        btn.before(input);
    }
    btn.removeAttribute("name");
    btn.type = "submit";
}"""


async def wait_for_required_element(
    page: Page,
    selector: str,
    request_url: str,
    *,
    timeout_ms: float | None = None,
    state: Literal["attached", "visible"] = "visible",
) -> ElementHandle:
    """Wait for a required selector; a miss/timeout is a transient.

    Args:
        page: The page to search.
        selector: The Playwright selector to wait for.
        request_url: The request's URL, used only in error messages.
        timeout_ms: The request's deadline; ``None`` leaves Playwright's
            default in place.
        state: What to wait for: ``"visible"`` (the default) for an element
            to be clicked, ``"attached"`` for one that only has to exist.

    Returns:
        The matched element handle.

    Raises:
        TransientException: If the selector times out or matches nothing.
    """
    try:
        element = await page.wait_for_selector(
            selector, timeout=timeout_ms, state=state
        )
    except PlaywrightTimeoutError as exc:
        raise TransientException(
            f"Selector timeout: {selector} ({request_url})",
            url=request_url,
            kind=TransientKind.INTERACTION,
        ) from exc
    if element is None:
        raise TransientException(
            f"Selector not found: {selector} ({request_url})",
            url=request_url,
            kind=TransientKind.INTERACTION,
        )
    return element


async def fill_form_fields(
    form: ElementHandle,
    field_data: FieldData,
    *,
    submitter: ElementHandle | None = None,
) -> None:
    """Populate form fields by name, each through :func:`fill_repeated_field`.

    The pairs are gathered by name, in order, into the values that name
    submits: several pairs (a checkbox group, a multi-select, same-named
    inputs) are repeated keys, each member selecting/checking/taking the
    matching value, and one pair is a one-value repeat: the HTTP transport
    posts its name once, so a second rendered control sharing that name
    must not submit either. The browser serializes the form in document
    order itself, which is the order the pairs are in.

    Args:
        form: The form element whose fields are populated.
        field_data: The ``(name, value)`` pairs the HTTP transport posts.
        submitter: The control the form will be submitted with, if any.

    Raises:
        TypeError: If an unresolved field resolver reaches the browser.
    """
    by_name: dict[str, list[str]] = {}
    for name, value in field_data:
        if callable(value):
            # Resolvers are awaited at enqueue time
            # (Request.resolve_deferred_fields); one surviving to the
            # browser means a request bypassed that path.
            raise TypeError(
                f"unresolved field resolver for {name!r} reached the browser"
            )
        values = by_name.setdefault(name, [])
        values.extend(value if isinstance(value, list) else [str(value)])
    # Most names are the form's own rendered defaults (``__VIEWSTATE``,
    # often hundreds of KB, among them). A name whose rendered submission
    # already equals its values is left alone: touching it would only cost
    # round trips and resend the value. Anything else — a changed name, or
    # one the form submits nothing for (no control, disabled, unchecked, a
    # submit control other than the submitter) — is filled.
    rendered: dict[str, list[str | None]] = {}
    for name, value in await form.evaluate(_SUBMISSION, submitter):
        rendered.setdefault(name, []).append(value)
    for name, values in by_name.items():
        if rendered.get(name) == [str(v) for v in values]:
            continue
        await fill_repeated_field(form, name, values, submitter=submitter)


#: The form's submission as it stands, ``[name, value]`` in document order.
#: ``FormData`` is exactly what the browser submits, the submitter's own
#: pair included when it is one of the form's submit buttons (``FormData``
#: refuses anything else). A file entry reads as ``null``, so its name
#: never matches.
_SUBMISSION = """(form, submitter) => Array.from(
    new FormData(
        form,
        submitter
            && submitter.form === form
            && (submitter.type === "submit" || submitter.type === "image")
            ? submitter
            : null
    ),
    ([name, value]) => [name, typeof value === "string" ? value : null]
)"""


async def fill_repeated_field(
    form: ElementHandle,
    name: str,
    values: Sequence[str],
    *,
    submitter: ElementHandle | None = None,
) -> None:
    """Replay a field's values (one, or a repeated key).

    A name's positions are the controls ``Form.submit`` counts for it: its
    enabled ``name=`` controls in document order, less the buttons, which
    send nothing unless one is ``submitter``. A ``<select multiple>`` first
    among them selects all matching options at once: several sharing the
    name and nothing else each select their share (see
    :func:`_select_shares`), and otherwise the first takes every value and
    the name's other controls are withheld; a name carried only by
    radios/checkboxes is set to exactly ``values``. The fallback assigns each value
    positionally: a lone text/hidden input or ``<select>``, repeated ones,
    and a name mixing boxes with other controls, where only a checked box
    holds a position (an unchecked one submits nothing). Values are
    assigned through ``.value``, never ``fill``: ``fill`` throws on a submit
    control (a typeless ``<button>``) and waits out its timeout on a
    read-only or invisible input, all of which submit their ``.value`` all
    the same. Surplus values — more than the form renders controls for — go
    as hidden inputs, as a name with no rendered control does, and surplus
    *controls* — more than the values reach — are withheld: ``field_data``
    is what the HTTP transport posts, and it posts exactly these repeats, no
    more and no fewer.
    """
    str_values = [str(v) for v in values]
    controls: list[tuple[ElementHandle, str]] = []
    for element in await form.query_selector_all(_enabled(name)):
        kind = await element.evaluate(_POSITION_KIND, submitter)
        if kind is not None:
            controls.append((element, kind))
    if not controls:
        # No rendered control for this name. ViaFormSubmit can carry
        # fields the form never showed (the merged overrides a scraper
        # passed to ``Form.submit``); inject a hidden input per value so
        # the browser submits them too, as the HTTP transport does.
        for str_value in str_values:
            await append_hidden_input(form, name, str_value)
        return
    first, first_kind = controls[0]
    if first_kind == "select-multiple":
        selects = [el for el, kind in controls if kind == "select-multiple"]
        if len(selects) < len(controls):
            # The select submits every value, so the name's other controls
            # must submit none: left alone, a cleared override still posted
            # a same-named hidden input's value the HTTP transport does not.
            await select_values(first, str_values)
            for element, _ in controls[1:]:
                await element.evaluate(_WITHHOLD, submitter)
            return
        shares = await _select_shares(selects, str_values)
        for select, share in zip(selects, shares):
            await select_values(select, share)
        return
    if all(kind in ("checked", "unchecked") for _, kind in controls):
        await set_checked_group(form, name, str_values)
        return
    controls = [(el, kind) for el, kind in controls if kind != "unchecked"]

    # Positional. The ``multiple`` check above is what sends a plain
    # ``<select>`` here, one value each: it holds one selected option, so
    # handing it the whole list would keep only the last value.
    for (element, kind), str_value in zip(controls, str_values):
        if kind == "select":
            await select_values(element, [str_value])
        else:
            await element.evaluate("(el, val) => el.value = val", str_value)
    for str_value in str_values[len(controls) :]:
        await append_hidden_input(form, name, str_value)
    # Controls the override did not reach. ``field_data`` is the whole
    # submission for this name — ``Form.submit`` replaced the rendered
    # defaults with the override, so a shorter list means fewer repeats, not
    # "fill a prefix" (a ``None`` entry is how a caller keeps one position's
    # default). Leaving them be would post a repeat the HTTP transport does
    # not, and blanking them would post an empty one.
    for element, _ in controls[len(str_values) :]:
        await element.evaluate(_WITHHOLD, submitter)


#: A ``<select>``'s options as ``[value, rendered selected]``.
_OPTIONS = (
    "(el) => Array.from(el.options, (o) => [o.value, o.defaultSelected])"
)


async def _select_shares(
    selects: Sequence[ElementHandle], values: Sequence[str]
) -> list[list[str]]:
    """The values each same-named ``<select multiple>`` selects.

    As ``Form.submit`` places them: each value selects one option carrying
    it, one rendered selected if any is, else the first in document order,
    and a value no option carries goes to the first select.

    Returns:
        One list of values per select, in ``selects`` order.
    """
    options = [await select.evaluate(_OPTIONS) for select in selects]
    wanted = list(dict.fromkeys(values))
    shares: list[list[str]] = [[] for _ in selects]
    for rendered in (True, False):
        for share, carried in zip(shares, options):
            for value, selected in carried:
                if selected == rendered and value in wanted:
                    wanted.remove(value)
                    share.append(value)
    shares[0].extend(wanted)
    return shares


#: How a ``name=`` element takes a position among its name's values, or
#: ``null`` when it takes none: it is not a form control, or it is a button
#: other than the submitter (a button submits only as the submitter). An
#: image button never submits its ``name=value``, only its click point.
#: The DOM ``type``, not the attribute: HTML types are case-insensitive
#: (``type="Checkbox"``), and the property is already normalized.
_POSITION_KIND = """(el, submitter) => {
    const tag = el.tagName.toLowerCase();
    if (!["input", "select", "textarea", "button"].includes(tag)) {
        return null;
    }
    if (el.type === "image") {
        return null;
    }
    const button = tag === "button"
        || ["submit", "reset", "button"].includes(el.type);
    if (button && el !== submitter) {
        return null;
    }
    if (el.type === "radio" || el.type === "checkbox") {
        return el.checked ? "checked" : "unchecked";
    }
    if (tag === "select") {
        return el.multiple ? "select-multiple" : "select";
    }
    return "value";
}"""

#: Keep a control's pair out of the submission. A disabled control is the
#: only one a browser omits; the submitter loses its name instead, which
#: leaves it submitting the form but sending no pair.
_WITHHOLD = """(el, submitter) => {
    if (el === submitter) {
        el.removeAttribute("name");
    } else {
        el.disabled = true;
    }
}"""


def _named(name: str) -> str:
    r"""A ``[name="…"]`` selector matching ``name`` exactly.

    A field name is page data and can hold anything: a raw ``"`` would end
    the CSS string early and a ``\`` escape the next character, so the
    lookup fails to parse (a bare ``PlaywrightError``, which
    ``execute_via_navigation`` does not map to a transient) or matches the
    wrong name. Both are escaped, and so is any control character, which a
    CSS string cannot hold raw (as a hex escape, ended by a space).

    Args:
        name: The field name to match.

    Returns:
        The selector, for ``query_selector`` on the form.
    """
    escaped = "".join(
        f"\\{ch}" if ch in '"\\' else f"\\{ord(ch):x} " if ch < " " else ch
        for ch in name
    )
    return f'[name="{escaped}"]'


def _enabled(name: str) -> str:
    """The ``name=`` controls ``find_form`` collects: none ``:disabled``.

    A disabled control never submits, so ``Form.submit`` gives it no
    position among a name's values. ``:disabled`` is the browser's own
    rule, a disabled ``<fieldset>`` included, which ``find_form`` follows.

    Args:
        name: The field name to match.

    Returns:
        The selector, for ``query_selector_all`` on the form.
    """
    return f"{_named(name)}:not(:disabled)"


_SELECT_VALUES = """(el, values) => {
    const wanted = [...values];
    for (const o of Array.from(el.options)) {
        const i = o.matches(":disabled") ? -1 : wanted.indexOf(o.value);
        o.selected = i >= 0;
        if (i >= 0) {
            wanted.splice(i, 1);
        }
    }
    for (const v of wanted) {
        el.add(new Option(v, v, false, true));
    }
}"""


async def select_values(select: ElementHandle, values: Sequence[str]) -> None:
    """Select exactly *values* on a ``<select>``, firing no page events.

    Selectedness is set directly, as every other control's value is, not
    through ``select_option``: its ``input``/``change`` events run the
    page's handlers mid-fill, and an ASP.NET ``AutoPostBack`` select posts
    the form from there, before the later fields are filled and before the
    caller's navigation wait begins. ``field_data`` is already the whole
    submission, so no handler has anything left to contribute.

    Each value selects one enabled option carrying it. ``field_data`` is
    what the HTTP transport posts, and it posts a value no such option
    carries as readily as any other: that value gets a selected
    ``<option>`` appended, as a name with no rendered control gets a hidden
    input.
    """
    await select.evaluate(_SELECT_VALUES, values)


_SET_CHECKED_GROUP = """(form, args) => {
    const boxes = Array.from(form.elements).filter(
        (el) => el.name === args.name
            && (el.type === "radio" || el.type === "checkbox")
            && !el.matches(":disabled")
    );
    const wanted = [...args.values];
    for (const el of boxes) {
        const i = wanted.indexOf(el.value);
        el.checked = i >= 0;
        if (i >= 0) {
            wanted.splice(i, 1);
        }
    }
    const unsent = [...args.values];
    for (const el of boxes) {
        const i = el.checked && !el.disabled ? unsent.indexOf(el.value) : -1;
        if (i >= 0) {
            unsent.splice(i, 1);
        }
    }
    return unsent;
}"""


async def set_checked_group(
    form: ElementHandle, name: str, values: Sequence[str]
) -> None:
    """Check exactly the ``name=`` radios/checkboxes whose value is in *values*.

    Each value checks one box, so a value given once checks one of two
    boxes carrying it. ``field_data`` is what the HTTP transport posts, so a
    rendered box the override left out is unchecked, and a value no enabled
    box submits (no box carries it, or a radio group was given two) goes as
    a hidden input, as a name with no rendered control does. Matching is on
    the DOM ``value``, so a box with no ``value`` attribute matches
    ``"on"``.
    """
    unsent: list[str] = await form.evaluate(
        _SET_CHECKED_GROUP, {"name": name, "values": values}
    )
    for value in unsent:
        await append_hidden_input(form, name, value)


async def append_hidden_input(
    form: ElementHandle, name: str, value: str
) -> None:
    """Append a ``<input type=hidden name=value>`` to ``form``.

    Used when ``field_data`` carries a name the rendered form never showed,
    so the submitted request matches what the HTTP transport sends. Name and
    value are passed as JS arguments (not interpolated), so any characters
    are safe.
    """
    await form.evaluate(
        """(form, args) => {
            const input = document.createElement('input');
            input.type = 'hidden';
            input.name = args.name;
            input.value = args.value;
            form.appendChild(input);
        }""",
        {"name": name, "value": value},
    )
