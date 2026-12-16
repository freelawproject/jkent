"""Tests for the page-element value objects (Form, FormField, Link)."""

from typing import Any

import pytest

from jkent.common.decorators import step
from jkent.common.page_element import (
    Form,
    FormField,
    Link,
    ViaFormSubmit,
    ViaLink,
)
from jkent.data_types import (
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    ParsedData,
    Request,
    Response,
    Selector,
    XPath,
)


def test_form_get_field():
    """Form.get_field should return the field by name."""
    fields = [
        FormField(name="username", field_type="input", value="john"),
        FormField(name="password", field_type="password", value="secret"),
        FormField(name="remember", field_type="checkbox", value="true"),
    ]
    form = Form(
        action="https://example.com/login",
        method="POST",
        fields=fields,
        selector=Selector.XPath("//form[@id='login']"),
    )

    # Find existing field
    username_field = form.get_field("username")
    assert username_field is not None
    assert username_field.name == "username"
    assert username_field.value == "john"

    # Non-existent field
    assert form.get_field("nonexistent") is None


def test_form_submit_post():
    """Form.submit should create a Request for POST forms."""
    fields = [
        FormField(name="username", field_type="input", value="john"),
        FormField(name="password", field_type="password", value="secret"),
    ]
    form = Form(
        action="https://example.com/login",
        method="POST",
        fields=fields,
        selector=Selector.XPath("//form[@id='login']"),
    )

    request = form.submit(step="test")

    assert request.request.url == "https://example.com/login"
    assert request.request.method == HttpMethod.POST
    assert request.via is not None
    assert isinstance(request.via, ViaFormSubmit)
    assert request.via.form_selector.value == "//form[@id='login']"
    assert request.via.form_selector.grammar == "xpath"
    assert request.via.field_data == [
        ("username", "john"),
        ("password", "secret"),
    ]


def test_form_submit_with_overrides():
    """Form.submit should merge field data with overrides."""
    fields = [
        FormField(name="username", field_type="input", value="john"),
        FormField(name="password", field_type="password", value="default"),
    ]
    form = Form(
        action="https://example.com/login",
        method="POST",
        fields=fields,
        selector=Selector.XPath("//form[@id='login']"),
    )

    request = form.submit(data={"password": "newsecret"}, step="test")

    assert request.via is not None
    assert isinstance(request.via, ViaFormSubmit)
    # Override should take precedence
    assert request.via.field_data == [
        ("username", "john"),
        ("password", "newsecret"),
    ]


def test_form_submit_with_submit_selector():
    """Form.submit should include submit_selector in ViaFormSubmit."""
    fields = [
        FormField(name="q", field_type="input", value="search term"),
    ]
    form = Form(
        action="https://example.com/search",
        method="GET",
        fields=fields,
        selector=Selector.XPath("//form[@id='search']"),
    )

    request = form.submit(
        submit_selector=XPath(".//button[@name='submit']"), step="test"
    )

    assert request.via is not None
    assert isinstance(request.via, ViaFormSubmit)
    # The grammar engine travels with it, so the transport's query_selector
    # never has to guess.
    assert request.via.submit_selector == "xpath=.//button[@name='submit']"


def test_form_submit_with_css_submit_selector():
    """A CSS()-wrapped submit_selector is accepted, picks the matching submit,
    and is stored as a Playwright-resolvable string."""
    fields = [
        FormField(name="q", field_type="input", value="term"),
        FormField(name="btnCancel", field_type="submit", value="Cancel"),
        FormField(name="btnFind", field_type="submit", value="Find"),
    ]
    form = Form(
        action="https://example.com/search",
        method="POST",
        fields=fields,
        selector=Selector.XPath("//form"),
    )

    request = form.submit(
        submit_selector=Selector.CSS("input[name='btnFind']"),
        step="test",
    )

    assert isinstance(request.via, ViaFormSubmit)
    # Only the activated submit control's name/value is sent — the predicate in
    # the CSS selector must resolve to btnFind, not the first submit (btnCancel).
    assert request.via.field_data == [("q", "term"), ("btnFind", "Find")]
    # Stored grammar-tagged so the Playwright transport resolves it unambiguously.
    assert request.via.submit_selector == "css=input[name='btnFind']"


def test_form_submit_with_xpath_submit_selector_object():
    """An XPath()-wrapped submit_selector is accepted and resolved like a CSS one."""
    fields = [
        FormField(name="q", field_type="input", value="term"),
        FormField(name="btnCancel", field_type="submit", value="Cancel"),
        FormField(name="btnFind", field_type="submit", value="Find"),
    ]
    form = Form(
        action="https://example.com/search",
        method="POST",
        fields=fields,
        selector=Selector.XPath("//form"),
    )

    request = form.submit(
        submit_selector=Selector.XPath("//input[@name='btnFind']"),
        step="test",
    )

    assert isinstance(request.via, ViaFormSubmit)
    assert request.via.field_data == [("q", "term"), ("btnFind", "Find")]
    assert request.via.submit_selector == "xpath=//input[@name='btnFind']"


def test_form_submit_with_selector_wrapped_data_keys():
    """data keys wrapped in CSS()/XPath() are unwrapped to their field names."""
    fields = [
        FormField(
            name="ctl00$cphMain$tbPartyNames", field_type="input", value="old"
        ),
        FormField(
            name="ctl00$cphMain$ddlFindParty", field_type="input", value="A"
        ),
    ]
    form = Form(
        action="https://example.com/search",
        method="POST",
        fields=fields,
        selector=Selector.XPath("//form"),
    )

    request = form.submit(
        data={
            Selector.CSS("ctl00$cphMain$tbPartyNames"): "query",
            Selector.XPath("ctl00$cphMain$ddlFindParty"): "FindOR",
        },
        step="test",
    )

    assert isinstance(request.via, ViaFormSubmit)
    assert request.via.field_data == [
        ("ctl00$cphMain$tbPartyNames", "query"),
        ("ctl00$cphMain$ddlFindParty", "FindOR"),
    ]


@pytest.mark.parametrize("method", ["POST", "GET"])
def test_form_submit_keeps_repeated_names_in_document_order(method: str):
    """A name repeated around another field is submitted where each one sits.

    A browser posts ``d0=a&n1=x&d0=b``; accumulating by name would hoist the
    second ``d0`` up to the first and post ``d0=a&d0=b&n1=x``.
    """
    form = Form(
        action="https://example.com/search",
        method=method,
        fields=[
            FormField(name="d0", field_type="text", value="a"),
            FormField(name="n1", field_type="text", value="x"),
            FormField(name="d0", field_type="text", value="b"),
            FormField(name="s0", field_type="submit", value="go"),
        ],
        selector=Selector.XPath("//form"),
    )

    request = form.submit(step="test")

    expected = [("d0", "a"), ("n1", "x"), ("d0", "b"), ("s0", "go")]
    assert isinstance(request.via, ViaFormSubmit)
    assert request.via.field_data == expected
    payload = (
        request.request.data if method == "POST" else request.request.params
    )
    assert payload == expected


def test_link_follow():
    """Link.follow should create a Request."""
    link = Link(
        url="https://example.com/detail/123",
        text="Case Details",
        selector=Selector.XPath("//a[@class='case-link'][1]"),
    )

    request = link.follow(step="testing")

    assert request.request.url == "https://example.com/detail/123"
    assert request.request.method == HttpMethod.GET
    assert request.via is not None
    assert isinstance(request.via, ViaLink)
    assert request.via.selector.value == "//a[@class='case-link'][1]"
    assert request.via.selector.grammar == "xpath"
    assert request.via.description == "link: Case Details"


def test_link_follow_accepts_request_kwargs():
    """Link.follow should pass request kwargs through, like Form.submit.

    Request is frozen, so follow() is the caller's only chance to set
    the step — without the passthrough every follow()-built
    request enters the queue with step="".
    """
    link = Link(
        url="https://example.com/detail/123",
        text="Case Details",
        selector=Selector.XPath("//a[@class='case-link'][1]"),
    )

    request = link.follow(
        step="parse_detail",
        accumulated_data={"case_name": "Ant v. Bee"},
        priority=3,
    )

    assert request.step == "parse_detail"
    assert request.accumulated_data == {"case_name": "Ant v. Bee"}
    assert request.priority == 3
    assert isinstance(request.via, ViaLink)


def test_link_follow_callable_step_resolved_by_name():
    """A followed link yielded from a @step resolves its Callable.

    This is the real authoring pattern: yield link.follow(
    step=self.parse_detail) and let the step machinery resolve
    the name and inherit the target step's priority.
    """

    class LinkScraper(BaseScraper[dict[str, Any]]):
        @step
        def parse_listing(self, response: Response):
            link = Link(
                url="https://example.com/detail/1",
                text="Case",
                selector=Selector.XPath("//a[1]"),
            )
            yield link.follow(step=self.parse_detail)

        @step(priority=2)
        def parse_detail(self, response: Response):
            yield ParsedData({"ok": True})

    scraper = LinkScraper()
    listing_request = Request(
        request=HTTPRequestParams(
            method=HttpMethod.GET, url="https://example.com/list"
        ),
        step="parse_listing",
    )
    response = Response(
        status_code=200,
        headers={},
        content=b"",
        text="",
        url="https://example.com/list",
        request=listing_request,
    )

    yields = list(scraper.parse_listing(response))

    assert len(yields) == 1
    assert yields[0].step == "parse_detail"
    assert yields[0].priority == 2  # inherited from the target step


def test_link_frozen():
    """Link should be a frozen dataclass."""
    link = Link(
        url="https://example.com/page",
        text="Test Page",
        selector=Selector.XPath("//a[@id='link1']"),
    )

    # Should not be able to modify
    with pytest.raises(AttributeError):
        link.url = "different"  # type: ignore[misc]


def test_form_frozen():
    """Form should be a frozen dataclass."""
    form = Form(
        action="https://example.com/submit",
        method="POST",
        fields=[],
        selector=Selector.XPath("//form"),
    )

    # Should not be able to modify
    with pytest.raises(AttributeError):
        form.action = "different"  # type: ignore[misc]
