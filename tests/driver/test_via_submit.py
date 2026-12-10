"""Browser-side submit choreography that has no HTTP counterpart.

What a filled form *submits* is checked against a real browser by the
generative rig (``tests/form_conformance``), which fans one
``Form.submit`` request across every transport and an independent browser
oracle. What is left here is the part that rig cannot see: which DOM path
``prepare_form_submit`` takes to fire the submission. The HTTP transport
just posts ``field_data``, so a wrong branch here is invisible to a
differential comparison — it shows up as a page that never navigates, or
as a bare ``PlaywrightError`` that ``execute_via_navigation`` does not map
to a transient, burning the request with its retry budget untouched.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, cast
from urllib.parse import urlencode

import lxml.html
import pytest
import pytest_asyncio
from playwright.async_api import ElementHandle, Page, Route, async_playwright

from jkent.common.exceptions import TransientException
from jkent.common.page_element import PageElement
from jkent.common.selectors import Selector
from jkent.common.via import FieldData, ViaFormSubmit
from jkent.data_types import CSS
from jkent.driver.via_actions import (
    execute_via_navigation,
    fill_form_fields,
    fill_repeated_field,
    prepare_form_submit,
)

# Every test drives a real Chromium: skip, not error, where none launches.
pytestmark = pytest.mark.usefixtures("require_browser")

URL = "https://example.gov/target"


@pytest_asyncio.fixture
async def page() -> AsyncIterator[Page]:
    """A blank Chromium page.

    Per-test rather than per-module: the suite pins fixtures to a
    function-scoped event loop, and a browser outliving its loop cannot be
    driven from the next one.
    """
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        yield await browser.new_page()
        await browser.close()


class TestSubmitElement:
    """``_SUBMIT_WITH`` must not assume the submitter is form-associated."""

    @pytest.mark.parametrize(
        ("markup", "selector"),
        [
            (
                "<input type='submit' name='go' value='Search'>",
                "input[name=go]",
            ),
            ("<a id='lb' href='javascript:__doPostBack()'>Search</a>", "a#lb"),
            ("<div id='lb' role='button'>Search</div>", "div#lb"),
        ],
        ids=["submit input", "LinkButton anchor", "div"],
    )
    async def test_a_non_form_element_submits_without_a_type_error(
        self, page: Page, markup: str, selector: str
    ) -> None:
        """``btn.form`` is null for an ``<a>``/``<div>`` submit selector.

        ASP.NET ``LinkButton`` s render as anchors and are plausible
        ``submit_selector`` values. Dereferencing the null raised a
        ``TypeError`` as a bare ``PlaywrightError``, which escapes
        ``execute_via_navigation``'s transient mapping and burns the request.
        """
        await page.set_content(f"<form id='f'>{markup}</form>")
        via = ViaFormSubmit(
            form_selector=CSS("form#f"),
            field_data=[],
            submit_selector=selector,
            description="search form",
        )
        submit = await prepare_form_submit(page, via, URL)
        # Stub the real submit: a navigation here would leave the page.
        await page.evaluate(
            "() => { const p = HTMLFormElement.prototype;"
            " p.submit = () => { window.__submitted = true; };"
            " p.requestSubmit = () => { window.__submitted = true; }; }"
        )

        await submit()

        assert await page.evaluate("() => window.__submitted") is True


class TestEventTargetBranch:
    """``__EVENTTARGET`` routes to a bare ``form.submit()`` only when set."""

    _WEBFORMS = (
        "<input type='hidden' name='__VIEWSTATE' value='abc'>"
        "<input type='hidden' name='__EVENTTARGET' value=''>"
        "<input type='submit' name='btnSearch' value='Search'>"
    )

    async def _route(self, page: Page, event_target: str) -> str:
        """Return which submit path ``prepare_form_submit`` chose."""
        await page.set_content(f"<form id='f'>{self._WEBFORMS}</form>")
        via = ViaFormSubmit(
            form_selector=CSS("form#f"),
            field_data=[
                ("__VIEWSTATE", "abc"),
                ("__EVENTTARGET", event_target),
                ("btnSearch", "Search"),
            ],
            submit_selector=None,
            description="search form",
        )
        submit = await prepare_form_submit(page, via, URL)
        await page.evaluate(
            "() => { const p = HTMLFormElement.prototype;"
            " p.submit = () => { window.__via = 'submit'; };"
            " p.requestSubmit = (b) => {"
            "   window.__via = 'requestSubmit:' + (b && b.name); }; }"
        )
        await submit()
        return await page.evaluate("() => window.__via")

    async def test_rendered_but_empty_uses_the_submit_button(
        self, page: Page
    ) -> None:
        """A WebForms page always renders an empty ``__EVENTTARGET``.

        ``Form.submit`` harvests every rendered field, so the hidden input is
        always in ``field_data``. Keying on its presence sent a real button
        submit down the postback path: the server got an empty event target
        and no ``btnSearch=Search`` and re-rendered the same page, while the
        HTTP transport posted the button and got results.
        """
        assert await self._route(page, "") == "requestSubmit:btnSearch"

    async def test_a_set_event_target_posts_back(self, page: Page) -> None:
        """A real ``__doPostBack`` target still gets the bare submit."""
        assert await self._route(page, "ctl00$grid") == "submit"


class TestNoSubmitControl:
    """A form with no submit control, and a selector that matches nothing."""

    _FORM = "<form id='f'><input type='text' name='q' value='x'></form>"

    def _via(self, submit_selector: str | None) -> ViaFormSubmit:
        return ViaFormSubmit(
            form_selector=CSS("form#f"),
            field_data=[("q", "x")],
            submit_selector=submit_selector,
            description="search form",
        )

    async def test_a_buttonless_form_submits_with_no_submitter(
        self, page: Page
    ) -> None:
        """The HTTP transport posts the fields alone; so must the browser."""
        await page.set_content(self._FORM)
        submit = await prepare_form_submit(page, self._via(None), URL)
        await page.evaluate(
            "() => { const p = HTMLFormElement.prototype;"
            " p.submit = () => { window.__via = 'submit'; };"
            " p.requestSubmit = (b) => {"
            "   window.__via = 'requestSubmit:' + b; }; }"
        )

        await submit()

        assert await page.evaluate("() => window.__via") == (
            "requestSubmit:undefined"
        )

    async def test_an_explicit_selector_that_matches_nothing_raises(
        self, page: Page
    ) -> None:
        """A named submitter that is not there is a miss, not a default."""
        await page.set_content(self._FORM)

        with pytest.raises(TransientException, match="not found in form"):
            await prepare_form_submit(page, self._via("#gone"), URL)


class TestImageSubmit:
    """An ``<input type=image>`` submitter (every ASP.NET ImageButton)."""

    @pytest.mark.parametrize(
        "submit_selector", ["#img", None], ids=["explicit", "default"]
    )
    async def test_an_image_submitter_is_filled_and_submits(
        self, page: Page, submit_selector: str | None
    ) -> None:
        """``Form.submit`` puts the image button's click point in ``field_data``.

        Replaying the button through ``fill()`` raised "Input of type image
        cannot be filled", a bare ``PlaywrightError`` that fails the request
        with its retry budget untouched. The click point must go once, at
        the button's place. Without a ``submit_selector``, ``Form.submit``
        counts the image button as the form's first submit control, so the
        browser's default submitter must too.
        """
        await page.set_content(
            "<form id='f'><input type='text' name='q' value='x'>"
            "<input type='image' id='img' name='img' alt='Search'></form>"
        )
        via = ViaFormSubmit(
            form_selector=CSS("form#f"),
            field_data=[("q", "x"), ("img.x", "0"), ("img.y", "0")],
            submit_selector=submit_selector,
            description="search form",
        )
        submit = await prepare_form_submit(page, via, URL)
        await page.evaluate(
            "() => { HTMLFormElement.prototype.requestSubmit = function (b) {"
            "   window.__via = b && b.id;"
            "   window.__sent = Array.from(new FormData(this, b)); }; }"
        )

        await submit()

        assert await page.evaluate("() => window.__via") == "img"
        assert await page.evaluate("() => window.__sent") == [
            list(pair) for pair in via.field_data
        ]


class TestSubmitsWhatHttpPosts:
    """The browser's POST body equals the HTTP transport's for one request.

    Each case builds the request with ``Form.submit`` on the parsed page,
    then replays its ``via`` on the same page in Chromium through
    ``execute_via_navigation``, and compares the body the browser really
    posted with the urlencoded ``field_data`` the HTTP transport posts.
    """

    _ORIGIN = "https://example.gov"

    async def _bodies(
        self,
        page: Page,
        form_html: str,
        data: Mapping[str | Selector, str | list[str | None]] | None = None,
        submit_selector: str | None = None,
    ) -> tuple[str, str]:
        """Return ``(http_body, browser_body)`` for one submission."""
        html = f"<html><body>{form_html}</body></html>"
        posted: list[str] = []

        async def serve(route: Route) -> None:
            if route.request.url.endswith("/target"):
                posted.append(route.request.post_data or "")
                await route.fulfill(
                    body="<p>done</p>", content_type="text/html"
                )
            else:
                await route.fulfill(body=html, content_type="text/html")

        await page.route(f"{self._ORIGIN}/**", serve)
        await page.goto(f"{self._ORIGIN}/form")
        form = PageElement(
            lxml.html.fromstring(html), f"{self._ORIGIN}/form"
        ).find_form(CSS("form"), "form")
        request = form.submit(
            data=data,
            submit_selector=CSS(submit_selector) if submit_selector else None,
            step="s",
        )
        assert isinstance(request.via, ViaFormSubmit)

        await execute_via_navigation(page, request.via, URL, timeout_ms=5000)

        # A list of pairs, some holding a value list: what ``Form.submit``
        # builds, and what the HTTP transport urlencodes.
        posts = cast("list[tuple[str, Any]]", request.request.data)
        return urlencode(posts, doseq=True), posted[-1]

    async def test_a_disabled_first_button_is_not_the_default_submitter(
        self, page: Page
    ) -> None:
        """``Form.submit`` never sees a disabled control.

        A greyed-out "Previous" ahead of "Search" is a common layout. The
        HTTP transport posts Search; a disabled submitter contributes
        nothing, so the browser must not pick it either.
        """
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target'>"
            "<input name='q' value='a'>"
            "<button name='prev' value='Prev' disabled>Prev</button>"
            "<button name='search' value='Search'>Search</button></form>",
        )

        assert browser == http == "q=a&search=Search"

    @pytest.mark.parametrize(
        ("buttons", "selector", "expected"),
        [
            (
                "<button id='prev' name='prev' value='Prev' disabled"
                " formaction='/elsewhere'>Prev</button>"
                "<button name='search' value='Search'>Search</button>",
                "#prev",
                "q=a&search=Search",
            ),
            (
                "<button name='go' value='1' disabled"
                " formaction='/elsewhere'>Go</button>"
                "<button name='go' value='2'>Go</button>",
                "[name=go]",
                "q=a&go=2",
            ),
        ],
        ids=["only a disabled match", "a disabled match first"],
    )
    async def test_a_submit_selector_skips_a_disabled_match(
        self, page: Page, buttons: str, selector: str, expected: str
    ) -> None:
        """A disabled control is never the submitter, named or not.

        ``Form.submit`` never sees a disabled control: it takes the first
        enabled submit control the selector names, else the form's first
        submit control. Clicking the disabled one instead submits through
        its ``formaction``, to the wrong place.
        """
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target'>"
            f"<input name='q' value='a'>{buttons}</form>",
            submit_selector=selector,
        )

        assert browser == http == expected

    async def test_an_override_skips_a_disabled_same_named_control(
        self, page: Page
    ) -> None:
        """The override goes to the enabled ``q``, not the disabled one.

        Counting the disabled control as a position wrote the value where it
        is never sent and disabled the enabled control as a surplus repeat.
        """
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target'>"
            "<input name='q' value='old' disabled>"
            "<input name='q' value='cur'>"
            "<button name='go' value='1'>Go</button></form>",
            {"q": "new"},
        )

        assert browser == http == "q=new&go=1"

    @pytest.mark.parametrize(
        ("controls", "expected"),
        [
            (
                "<input type='hidden' name='__EVENTTARGET' value='grid'>"
                "<input name='submit' value='s'>",
                "__EVENTTARGET=grid&submit=s",
            ),
            (
                "<input name='requestSubmit' value='r'>"
                "<button name='go' value='1'>Go</button>",
                "requestSubmit=r&go=1",
            ),
        ],
        ids=["submit", "requestSubmit"],
    )
    async def test_a_control_shadowing_a_form_method_still_submits(
        self, page: Page, controls: str, expected: str
    ) -> None:
        """A named control shadows the form method of the same name.

        ``form.submit`` is then the ``<input>``, and calling it raises a
        ``TypeError`` that surfaces as a bare ``PlaywrightError``, which
        ``execute_via_navigation`` does not map to a transient.
        """
        http, browser = await self._bodies(
            page, f"<form method='post' action='/target'>{controls}</form>"
        )

        assert browser == http == expected

    async def test_a_submitter_formtarget_does_not_open_a_new_tab(
        self, page: Page
    ) -> None:
        """``requestSubmit(btn)`` takes the button's ``formtarget`` over the
        form's ``target``: a new tab the navigation wait never sees."""
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target' target='_blank'>"
            "<input name='q' value='a'>"
            "<button name='go' value='1' formtarget='_blank'>Go</button>"
            "</form>",
        )

        assert browser == http == "q=a&go=1"
        assert len(page.context.pages) == 1

    @pytest.mark.parametrize(
        ("controls", "data", "submit_selector", "expected"),
        [
            (
                "<input name='x' value='t'><button name='x' value='go'>Go"
                "</button>",
                {"x": "new"},
                None,
                "x=new",
            ),
            (
                "<input name='x' value='t'><button name='x' value='go'>Go"
                "</button>",
                {"x": "t"},
                None,
                "x=t",
            ),
            (
                "<input name='t' value='1'>"
                "<button name='x' value='a'>A</button>"
                "<button name='x' value='b'>B</button>",
                {"x": "z"},
                "[value='b']",
                "t=1&x=z",
            ),
        ],
        ids=["submitter past the value", "unchanged text", "second button"],
    )
    async def test_a_scalar_override_on_the_submitters_name(
        self,
        page: Page,
        controls: str,
        data: Mapping[str | Selector, str | list[str | None]],
        submit_selector: str | None,
        expected: str,
    ) -> None:
        """A name's positions are its controls plus the submitter only.

        A submit button that is not the submitter sends nothing, so a value
        written to it is lost; the submitter sends its pair on its own, so
        it must not when the override's values stop short of it.
        """
        http, browser = await self._bodies(
            page,
            f"<form method='post' action='/target'>{controls}</form>",
            data,
            submit_selector,
        )

        assert browser == http == expected

    @pytest.mark.parametrize(
        ("controls", "data", "expected"),
        [
            (
                "<input type='checkbox' name='x' value='yes' checked>"
                "<input type='checkbox' name='x' value='yes' checked>",
                {"x": "yes"},
                "x=yes",
            ),
            (
                "<input type='checkbox' name='x' value='yes' checked>"
                "<input type='hidden' name='x' value='no'>",
                {"x": "yes"},
                "x=yes",
            ),
            (
                "<input type='hidden' name='x' value='no'>"
                "<input type='checkbox' name='x' value='yes' checked>"
                "<input type='checkbox' name='x' value='maybe'>",
                {"x": ["a", "b", "c"]},
                "x=a&x=b&x=c",
            ),
            (
                "<input type='radio' name='r' value='a' checked>"
                "<input type='radio' name='r' value='b'>",
                {"r": "b"},
                "r=b",
            ),
        ],
        ids=["duplicate values", "box then hidden", "hidden first", "radio"],
    )
    async def test_an_override_on_a_checkbox_name(
        self,
        page: Page,
        controls: str,
        data: Mapping[str | Selector, str | list[str | None]],
        expected: str,
    ) -> None:
        """Each value checks one box, and a name's other controls count.

        Two boxes carrying the value one override names must not both go,
        and a same-named control that is not a box holds a position like
        any other: left alone, it posted a repeat the HTTP transport does
        not.
        """
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target'>"
            f"{controls}<button>Go</button></form>",
            data,
        )

        assert browser == http == expected

    @pytest.mark.parametrize(
        ("controls", "data", "expected"),
        [
            (
                "<input name='q' value='a'>"
                "<input type='image' name='img' alt='Go'>",
                {"img.x": "10", "img.y": "20"},
                "q=a&img.x=10&img.y=20",
            ),
            (
                "<input name='q' value='a'>"
                "<input type='image' name='img' alt='Go'>"
                "<input name='t' value='z'>",
                {"img.x": "10", "img.y": "20"},
                "q=a&img.x=10&img.y=20&t=z",
            ),
            (
                "<input type='hidden' name='img.x' value='h1'>"
                "<input type='hidden' name='img.y' value='h2'>"
                "<input type='image' name='img' alt='Go'>",
                None,
                "img.x=h1&img.y=h2&img.x=0&img.y=0",
            ),
            (
                "<input name='q' value='a'><input type='image' alt='Go'>",
                {"x": "3"},
                "q=a&x=3&y=0",
            ),
        ],
        ids=[
            "override",
            "override before a field",
            "same-named fields first",
            "unnamed",
        ],
    )
    async def test_an_image_submitters_click_point(
        self,
        page: Page,
        controls: str,
        data: Mapping[str | Selector, str | list[str | None]] | None,
        expected: str,
    ) -> None:
        """The image button's click point is the one ``field_data`` gives it.

        Left to the button, the point was always ``0``/``0``, whatever the
        override, and the pair dropped from ``field_data`` as the button's
        own could be a same-named field's.
        """
        http, browser = await self._bodies(
            page,
            f"<form method='post' action='/target'>{controls}</form>",
            data,
        )

        assert browser == http == expected

    @pytest.mark.parametrize(
        ("data", "expected"),
        [
            ({"x": []}, "go=1"),
            ({"x": ["c"]}, "x=c&go=1"),
            ({"x": ["b", "c"]}, "x=b&x=c&go=1"),
        ],
        ids=["cleared", "one value", "two values"],
    )
    async def test_an_override_on_a_multi_select_name(
        self,
        page: Page,
        data: Mapping[str | Selector, str | list[str | None]],
        expected: str,
    ) -> None:
        """A multi-select's values leave none for its name's other controls.

        The select took every value and the fill stopped there, so a
        same-named hidden input after it still posted its own value: a
        cleared filter the HTTP transport sends no ``x`` for still sent one.
        """
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target'>"
            "<select multiple name='x'>"
            "<option value='a' selected>a</option>"
            "<option value='b'>b</option>"
            "<option value='c'>c</option></select>"
            "<input type='hidden' name='x' value='z'>"
            "<button name='go' value='1'>Go</button></form>",
            data,
        )

        assert browser == http == expected

    async def test_an_autopostback_select_does_not_submit_mid_fill(
        self, page: Page
    ) -> None:
        """Filling a select fires none of the page's event handlers.

        An ASP.NET ``AutoPostBack`` select posts back on ``change``. Filled
        through ``select_option``, it posted the form there, mid-fill, with
        the later overrides not yet applied and before the navigation wait
        began.
        """
        http, browser = await self._bodies(
            page,
            "<script>function __doPostBack(t) {"
            " const f = document.forms[0];"
            " f.__EVENTTARGET.value = t; f.submit(); }</script>"
            "<form method='post' action='/target'>"
            "<input type='hidden' name='__EVENTTARGET' value=''>"
            "<select name='s' onchange=\"__doPostBack('s')\">"
            "<option value='a' selected>a</option>"
            "<option value='b'>b</option></select>"
            "<input name='q' value='old'>"
            "<button name='go' value='1'>Go</button></form>",
            {"s": "b", "q": "new"},
        )

        assert browser == http == "__EVENTTARGET=&s=b&q=new&go=1"

    @pytest.mark.parametrize(
        "options",
        [
            "<option value='a'>a</option><option value='b' disabled>b</option>",
            "<option value='a'>a</option>"
            "<optgroup disabled><option value='b'>b</option></optgroup>",
        ],
        ids=["disabled option", "disabled optgroup"],
    )
    async def test_an_override_naming_a_disabled_option(
        self, page: Page, options: str
    ) -> None:
        """A disabled option never submits, so it cannot carry the value.

        ``select_option`` waited on it to the request's timeout, and a
        selected disabled option posts nothing; the value goes as an option
        of its own, as one no option carries does.
        """
        http, browser = await self._bodies(
            page,
            "<form method='post' action='/target'>"
            f"<select name='s'>{options}</select>"
            "<button name='go' value='1'>Go</button></form>",
            {"s": "b"},
        )

        assert browser == http == "s=b&go=1"


#: Each forwarded call: method name, positional and keyword arguments.
_Calls = list[tuple[str, tuple[Any, ...], dict[str, Any]]]


class _CountingHandle:
    """An ``ElementHandle`` stand-in that records every call it forwards.

    Each call is one browser round trip; handles it returns are wrapped
    too, so calls on the fields a lookup found are counted with the form's.
    """

    def __init__(self, handle: ElementHandle, calls: _Calls) -> None:
        self._handle = handle
        self._calls = calls

    def __getattr__(self, attr: str) -> Any:
        method = getattr(self._handle, attr)

        async def call(*args: Any, **kwargs: Any) -> Any:
            self._calls.append((attr, args, kwargs))
            result = await method(*args, **kwargs)
            if isinstance(result, ElementHandle):
                return _CountingHandle(result, self._calls)
            if isinstance(result, list):
                return [
                    _CountingHandle(r, self._calls)
                    if isinstance(r, ElementHandle)
                    else r
                    for r in result
                ]
            return result

        return call


class TestFillRoundTrips:
    """Names whose rendered submission already matches cost no round trip."""

    _VIEWSTATE = "v" * 300_000

    _FORM = (
        "<form id='f'>"
        f"<input type='hidden' name='__VIEWSTATE' value='{_VIEWSTATE}'>"
        "<input type='hidden' name='__EVENTTARGET' value=''>"
        "<input type='hidden' name='__EVENTVALIDATION' value='ev'>"
        + "".join(
            f"<input type='text' name='t{i}' value='v{i}'>" for i in range(10)
        )
        + "<select name='s'><option value='a'>a</option>"
        "<option value='b' selected>b</option></select>"
        "<input type='checkbox' name='c' value='x' checked>"
        "<input type='checkbox' name='c' value='y'>"
        "<input type='radio' name='r' value='p'>"
        "<input type='radio' name='r' value='q' checked>"
        "<textarea name='ta'>body</textarea>"
        "<input type='text' name='q' value='old'>"
        "<input type='submit' name='go' value='Search'>"
        "</form>"
    )

    _FIELDS: FieldData = [
        ("__VIEWSTATE", _VIEWSTATE),
        ("__EVENTTARGET", ""),
        ("__EVENTVALIDATION", "ev"),
        *((f"t{i}", f"v{i}") for i in range(10)),
        ("s", "b"),
        ("c", "x"),
        ("r", "q"),
        ("ta", "body"),
        ("q", "new"),
    ]

    async def test_only_the_changed_name_is_sent_to_the_browser(
        self, page: Page
    ) -> None:
        """One snapshot call, then only the override's own fill.

        Every name ``Form.submit`` harvested unchanged used to cost 4-5
        round trips, and ``__VIEWSTATE`` (often hundreds of KB) was shipped
        over the protocol only to be assigned to the input already holding
        it.
        """
        await page.set_content(self._FORM)
        baseline: _Calls = []
        form = await page.query_selector("form#f")
        assert form is not None
        await fill_repeated_field(
            cast("ElementHandle", _CountingHandle(form, baseline)),
            "q",
            ["new"],
        )
        await page.set_content(self._FORM)
        form = await page.query_selector("form#f")
        assert form is not None
        calls: _Calls = []

        await fill_form_fields(
            cast("ElementHandle", _CountingHandle(form, calls)), self._FIELDS
        )

        assert len(calls) == 1 + len(baseline)
        assert self._VIEWSTATE not in repr(calls)
        assert await form.evaluate("(f) => Array.from(new FormData(f))") == [
            list(pair) for pair in self._FIELDS
        ]
