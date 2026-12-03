"""Async field-resolver resolution (``Request.resolve_deferred_fields``).

A ``FieldResolver`` — a zero-arg async callable — can stand in for a form
field value so a scraper can fetch it from an external service (e.g. an
image-captcha solver). The driver awaits resolvers when the yielded request
is enqueued, so only concrete values reach serialization and the transports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from lxml import html

from jkent.common.page_element import Form, FormField, PageElement
from jkent.common.via import FormPlaceholder
from jkent.data_types import (
    FieldResolver,
    FieldValue,
    HttpMethod,
    HTTPRequestParams,
    Request,
    Selector,
    SkipDeduplicationCheck,
    ViaFormSubmit,
)
from jkent.driver.unified_driver.persistence import RequestQueue

if TYPE_CHECKING:
    from jkent.driver.database_engine.sql_manager import SQLManager


def _search_form(method: str = "POST") -> Form:
    return Form(
        action="https://example.com/search",
        method=method,
        fields=[
            FormField(name="q", field_type="text", value=""),
            FormField(name="captcha", field_type="text", value=""),
        ],
        selector=Selector.XPath("//form[@id='search']"),
    )


def _counting_resolver(
    value: FieldValue,
) -> tuple[FieldResolver, dict[str, int]]:
    """A resolver that records how many times it was awaited."""
    calls = {"count": 0}

    async def resolve() -> FieldValue:
        calls["count"] += 1
        return value

    return resolve, calls


def test_form_submit_carries_resolver_in_both_payload_and_via():
    """The same placeholder, wrapping the resolver, lands in the HTTP
    payload and the via."""
    resolver, _ = _counting_resolver("solved")
    request = _search_form().submit(
        data={"q": "smith", "captcha": resolver}, step="parse"
    )

    assert isinstance(request.via, ViaFormSubmit)
    assert isinstance(request.request.data, list)
    name, placeholder = request.request.data[1]
    assert name == "captcha"
    assert isinstance(placeholder, FormPlaceholder)
    assert placeholder.resolver is resolver
    assert request.via.field_data[1] == ("captcha", placeholder)


async def test_resolve_substitutes_post_data_and_via():
    resolver, calls = _counting_resolver("solved")
    request = _search_form().submit(
        data={"q": "smith", "captcha": resolver}, step="parse"
    )

    resolved = await request.resolve_deferred_fields()

    assert isinstance(resolved.via, ViaFormSubmit)
    expected = [("q", "smith"), ("captcha", "solved")]
    assert resolved.request.data == expected
    assert resolved.via.field_data == expected
    # One external call even though the resolver appears in two places.
    assert calls["count"] == 1


async def test_resolve_substitutes_get_params():
    resolver, _ = _counting_resolver("solved")
    request = _search_form(method="GET").submit(
        data={"captcha": resolver}, step="parse"
    )

    resolved = await request.resolve_deferred_fields()

    assert resolved.request.params == [("q", ""), ("captcha", "solved")]
    assert isinstance(resolved.via, ViaFormSubmit)
    assert resolved.via.field_data == [("q", ""), ("captcha", "solved")]


async def test_resolver_may_return_a_list():
    resolver, _ = _counting_resolver(["a", "b"])
    request = _search_form().submit(data={"captcha": resolver}, step="parse")

    resolved = await request.resolve_deferred_fields()

    # The value past the one control goes where a surplus value goes.
    assert resolved.request.data == [
        ("q", ""),
        ("captcha", "a"),
        ("captcha", "b"),
    ]


def _split_form() -> Form:
    """``d`` rendered twice, around ``n``, then a submit button."""
    return Form(
        action="https://example.com/search",
        method="POST",
        fields=[
            FormField(name="d", field_type="text", value="1"),
            FormField(name="n", field_type="text", value="x"),
            FormField(name="d", field_type="text", value="2"),
            FormField(name="go", field_type="submit", value="1"),
        ],
        selector=Selector.XPath("//form"),
    )


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (["u", "v"], [("d", "u"), ("n", "x"), ("d", "v"), ("go", "1")]),
        (["u"], [("d", "u"), ("n", "x"), ("go", "1")]),
        ("s", [("d", "s"), ("n", "x"), ("go", "1")]),
        ([], [("d", []), ("n", "x"), ("go", "1")]),
        (
            ["u", "v", "w"],
            [("d", "u"), ("n", "x"), ("d", "v"), ("go", "1"), ("d", "w")],
        ),
    ],
)
async def test_resolver_result_spreads_like_a_list(
    result: FieldValue, expected: list[tuple[str, FieldValue]]
):
    """A resolver over a repeated name fills each control, as a list does.

    The list given directly is laid over the controls by ``Form.submit``;
    a resolver's result has to land on the wire the same way.
    """
    resolver, _ = _counting_resolver(result)
    request = _split_form().submit(data={"d": resolver}, step="parse")

    resolved = await request.resolve_deferred_fields()

    assert isinstance(resolved.via, ViaFormSubmit)
    assert resolved.request.data == expected
    assert resolved.via.field_data == expected
    direct = _split_form().submit(
        data={
            "d": list[str | None](result)
            if isinstance(result, list)
            else result
        },
        step="parse",
    )
    assert resolved.request.data == direct.request.data


_AFTER = '<input name="after" value="x"/>'
_POSTBACK_FORM = (
    '<input type="submit" name="go" value="Search"/>'
    '<input type="hidden" name="__EVENTTARGET" value=""/>' + _AFTER
)


@pytest.mark.parametrize(
    ("controls", "name", "result"),
    [
        pytest.param(
            '<input name="r" type="radio" value="a"/>'
            + _AFTER
            + '<input name="r" type="radio" value="b" checked/>',
            "r",
            "b",
            id="a radio group's value stays at its checked box",
        ),
        pytest.param(
            '<input name="t" type="checkbox" value="a"/>'
            + _AFTER
            + '<input name="t" type="checkbox" value="b"/>',
            "t",
            ["b"],
            id="a checkbox group's value goes to the box carrying it",
        ),
        pytest.param(
            '<input name="t" type="checkbox" value="a" checked/>'
            + _AFTER
            + '<input name="t" type="checkbox" value="b"/>'
            + '<input name="z" value="1"/>',
            "t",
            ["z", "b"],
            id="a value no box carries still goes after the rendered fields",
        ),
        pytest.param(
            '<select name="s" multiple><option>a</option><option>b</option>'
            "</select>" + _AFTER,
            "s",
            ["z", "b"],
            id="a multi-select takes its values at the select",
        ),
        pytest.param(
            _POSTBACK_FORM,
            "__EVENTTARGET",
            "",
            id="a blank event target submits with the button",
        ),
        pytest.param(
            _POSTBACK_FORM,
            "__EVENTTARGET",
            "grid",
            id="an event target posts back without the button",
        ),
    ],
)
async def test_resolver_result_lands_where_the_value_would(
    controls: str, name: str, result: FieldValue
):
    """A resolver's result is placed as the same value given directly.

    A group's or multi-select's boxes and options say where each value
    goes, so its result cannot be placed until it is known.
    """
    form = PageElement(
        html.fromstring(f'<form action="/x" method="post">{controls}</form>'),
        "https://example.com/",
    ).find_form(Selector.XPath("//form"), "form")
    resolver, _ = _counting_resolver(result)

    resolved = await form.submit(
        data={name: resolver}, step="parse"
    ).resolve_deferred_fields()

    direct = form.submit(
        data={
            name: list[str | None](result)
            if isinstance(result, list)
            else result
        },
        step="parse",
    )
    assert resolved.request.data == direct.request.data
    assert isinstance(resolved.via, ViaFormSubmit)
    assert resolved.via.field_data == direct.request.data


async def test_resolve_works_without_via():
    """A hand-built request (no form) can carry resolvers in data."""

    async def resolve() -> str:
        return "token"

    request = Request(
        request=HTTPRequestParams(
            url="https://example.com/api",
            method=HttpMethod.POST,
            data={"token": resolve},
        ),
        step="parse",
    )

    resolved = await request.resolve_deferred_fields()

    assert resolved.request.data == {"token": "token"}
    assert resolved.via is None


@pytest.mark.parametrize("field", ["params", "data"])
async def test_resolve_substitutes_pair_list_payloads(field: str):
    """A resolver in a pair list is awaited like one in a dict.

    The scan covered dicts only, so the resolver's repr went on the wire
    and into the dedup key.
    """
    resolver, calls = _counting_resolver("solved")

    def build(value: FieldValue | FieldResolver) -> Request:
        pairs = [("q", "a"), ("captcha", value), ("q", "b")]
        return Request(
            request=HTTPRequestParams(
                url="https://example.com/api",
                method=HttpMethod.POST,
                params=pairs if field == "params" else None,
                data=pairs if field == "data" else None,
            ),
            step="parse",
        )

    resolved = await build(resolver).resolve_deferred_fields()

    assert getattr(resolved.request, field) == [
        ("q", "a"),
        ("captcha", "solved"),
        ("q", "b"),
    ]
    assert calls["count"] == 1
    assert (
        resolved.effective_deduplication_key
        == build("solved").effective_deduplication_key
    )


@pytest.mark.parametrize("result", ["abc", ["a", "b"]])
async def test_hand_built_pairs_keep_every_use_of_a_resolver(
    result: FieldValue,
):
    """A resolver used twice in a hand-built pair list fills both pairs.

    Only ``Form.submit`` lays a resolver over a name's controls; a caller's
    own pairs are what it supplied, each taking the whole result.
    """
    resolver, calls = _counting_resolver(result)
    request = Request(
        request=HTTPRequestParams(
            url="https://example.com/api",
            method=HttpMethod.POST,
            data=[("token", resolver), ("row", "1"), ("token", resolver)],
        ),
        step="parse",
    )

    resolved = await request.resolve_deferred_fields()

    assert resolved.request.data == [
        ("token", result),
        ("row", "1"),
        ("token", result),
    ]
    assert calls["count"] == 1


async def test_no_resolvers_returns_self():
    request = _search_form().submit(data={"q": "smith"}, step="parse")
    assert await request.resolve_deferred_fields() is request


async def test_auto_dedup_key_regenerated_from_resolved_values():
    """The auto key must hash the resolved values, not the resolver's repr."""
    resolver, _ = _counting_resolver("solved")
    request = _search_form().submit(
        data={"q": "smith", "captcha": resolver}, step="parse"
    )
    concrete = _search_form().submit(
        data={"q": "smith", "captcha": "solved"}, step="parse"
    )

    resolved = await request.resolve_deferred_fields()

    assert (
        resolved.effective_deduplication_key
        != request.effective_deduplication_key
    )
    assert (
        resolved.effective_deduplication_key
        == concrete.effective_deduplication_key
    )


async def test_explicit_dedup_key_preserved():
    resolver, _ = _counting_resolver("solved")
    request = _search_form().submit(
        data={"captcha": resolver},
        deduplication_key="my-key",
        step="parse",
    )

    resolved = await request.resolve_deferred_fields()

    assert resolved.deduplication_key == "my-key"


async def test_skip_dedup_sentinel_preserved():
    resolver, _ = _counting_resolver("solved")
    request = _search_form().submit(
        data={"captcha": resolver},
        deduplication_key=SkipDeduplicationCheck.SKIP,
        step="parse",
    )

    resolved = await request.resolve_deferred_fields()

    assert resolved.deduplication_key is SkipDeduplicationCheck.SKIP


async def test_sync_callable_rejected():
    request = _search_form().submit(
        data={"captcha": lambda: "solved"},  # type: ignore[dict-item]
        step="parse",
    )

    with pytest.raises(TypeError, match="async"):
        await request.resolve_deferred_fields()


async def test_wrong_return_type_rejected():
    async def resolve() -> int:
        return 42

    request = _search_form().submit(
        data={"captcha": resolve},  # type: ignore[dict-item]
        step="parse",
    )

    with pytest.raises(TypeError, match=r"str \| list\[str\]"):
        await request.resolve_deferred_fields()


async def test_resolver_exception_propagates():
    async def resolve() -> str:
        raise RuntimeError("captcha service down")

    request = _search_form().submit(data={"captcha": resolve}, step="parse")

    with pytest.raises(RuntimeError, match="captcha service down"):
        await request.resolve_deferred_fields()


async def test_prepare_enqueue_serializes_resolved_values():
    """The enqueue path resolves before serialization: the row carries the
    concrete value in both the body and via_json."""
    resolver, calls = _counting_resolver("solved")
    request = _search_form().submit(
        data={"q": "smith", "captcha": resolver}, step="parse"
    )
    parent = Request(
        request=HTTPRequestParams(
            url="https://example.com/", method=HttpMethod.GET
        ),
        step="parse",
        current_location="https://example.com/",
    )

    # No DB needed with parent_id: (de)serialization only.
    queue = RequestQueue(cast("SQLManager", None))
    request_data = await queue._prepare_enqueue(
        request, parent, parent_request_id=1
    )

    assert calls["count"] == 1
    assert request_data.body is not None
    assert b"solved" in request_data.body
    assert request_data.via_json is not None
    assert '["captcha","solved"]' in request_data.via_json
    assert "resolve" not in request_data.via_json
    # The key is the resolved request's, as if the value had been concrete.
    concrete = _search_form().submit(
        data={"q": "smith", "captcha": "solved"}, step="parse"
    )
    assert request_data.deduplication_key == (
        concrete.effective_deduplication_key
    )
