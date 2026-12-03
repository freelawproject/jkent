"""How a request was produced — the ``via`` models.

A via records the browser action that yielded a
:class:`~jkent.common.request.Request` (following a link, submitting a form)
so the Playwright transport can replay it; the HTTP transport reads only the
request itself. ``via_json`` is the stored form and :func:`via_from_json` its
one reader.

A leaf: imports only :mod:`jkent.common.selectors`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated, Literal

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict, Field, TypeAdapter

from jkent.common.selectors import Selector

__all__ = [
    "FieldData",
    "FieldResolver",
    "FieldValue",
    "FormPlaceholder",
    "Via",
    "ViaFormSubmit",
    "ViaLink",
    "via_from_json",
]


class _ViaBase(PydanticBaseModel):
    """Shared config for the via models.

    Frozen: a via describes an action already taken, so nothing should
    rewrite one after the fact.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    def to_json(self) -> str:
        """This via as the ``via_json`` wire format.

        Returns:
            The JSON a ``via_json`` column stores; see
            :func:`via_from_json` for the inverse and the shape.
        """
        return self.model_dump_json()


class ViaLink(_ViaBase):
    """Describes a request produced by following a link.

    Enables the Playwright driver to replay the browser action that corresponds
    to the request (clicking the link). The HTTP driver ignores this field.

    Attributes:
        type: Discriminator for the ``via_json`` union.
        selector: The :class:`Selector` that found the <a> element. Its grammar
            lets the driver route it to Playwright's engine without re-running
            the prefix heuristic.
        description: Human-readable description of the link.
    """

    type: Literal["link"] = "link"
    selector: Selector
    description: str


# A form field's submitted value, or an async resolver for one. A resolver
# is a zero-arg async callable the driver awaits when the yielded request is
# enqueued — use it to fetch the value from an external service (e.g. an
# image-captcha solver), closing over whatever the call needs. Only concrete
# values ever reach the DB or the transports.
FieldValue = str | list[str]
FieldResolver = Callable[[], Awaitable[FieldValue]]

#: A form submission as ``(name, value)`` pairs, in the order a browser sends
#: them: document order, with a name repeated once per control that submits
#: it. A list value submits each item at that position (a resolver may
#: return one); an empty list submits nothing, but still says the name was
#: overridden, so the browser transport clears its rendered controls.
FieldData = list[tuple[str, FieldValue | FieldResolver]]


class FormPlaceholder:
    """A :data:`FieldResolver` as ``Form.submit`` places it in its pairs.

    Which boxes, options or controls an override's values take, and where
    they submit, depends on the values, so ``Form.submit`` cannot lay out a
    resolver's until it has one. It stands the placeholder in at the name's
    first control, and :meth:`Request.resolve_deferred_fields` replaces
    the pairs with :attr:`merge`'s, laid out with the result as the value
    itself would be. A resolver a caller put in pairs of their own is not
    wrapped, and its result replaces each pair it fills.

    Attributes:
        resolver: The caller's resolver.
        merge: The form's pairs, given every resolver's result by the
            resolver's ``id``.
    """

    __slots__ = ("merge", "resolver")

    def __init__(
        self,
        resolver: FieldResolver,
        merge: Callable[[Mapping[int, FieldValue]], FieldData],
    ) -> None:
        """Wrap ``resolver``, whose form's pairs ``merge`` lays out."""
        self.resolver = resolver
        self.merge = merge

    def __call__(self) -> Awaitable[FieldValue]:
        """Call the wrapped resolver.

        Returns:
            What the resolver returns.
        """
        return self.resolver()


class ViaFormSubmit(_ViaBase):
    """Describes a request produced by submitting a form.

    Enables the Http and Browser based transports to have a unified interface for
    submitting a form.

    Attributes:
        type: Discriminator for the ``via_json`` union.
        form_selector: The :class:`Selector` that found the <form> element. Its
            grammar lets the driver route it to Playwright's engine without
            re-running the prefix heuristic.
        submit_selector: Selector relative to the form for the submit element.
        field_data: Merged field values (defaults + overrides) as ordered
            :data:`FieldData` pairs, in the order the HTTP transport posts
            them. A :data:`FieldResolver` value is awaited at enqueue time (see
            :meth:`Request.resolve_deferred_fields`) — serializing one is an
            error, which is why the driver resolves them before storing.
        description: Human-readable description of the form.
    """

    type: Literal["form_submit"] = "form_submit"
    form_selector: Selector
    submit_selector: str | None
    field_data: FieldData
    description: str


#: The ``via_json`` column's content: one of the via models, told apart by
#: their ``type`` field. A third via is one more class and one more literal —
#: the writer and the reader both follow from the union.
Via = Annotated[ViaLink | ViaFormSubmit, Field(discriminator="type")]

_VIA_ADAPTER: TypeAdapter[Via] = TypeAdapter(Via)


def via_from_json(raw: str) -> ViaLink | ViaFormSubmit:
    """Rebuild a via from the ``via_json`` wire format.

    The inverse of :meth:`ViaLink.to_json` / :meth:`ViaFormSubmit.to_json` —
    the single reader for the ``via_json`` column consumers store and inspect
    (the driver's queue, a host's request reconstruction). Shape:
    link → ``{type, selector, description}``; form_submit →
    ``{type, form_selector, submit_selector, field_data, description}``, where
    each selector is ``{value, grammar}``.

    The reader is strict about that shape: a flat
    ``selector``/``selector_type`` pair is rejected rather than parsed by
    guessing the grammar from the selector's prefix. JSON matching neither
    shape surfaces as the ``ValueError`` pydantic raises.

    Args:
        raw: The stored ``via_json`` text.

    Returns:
        The via the discriminator selected.
    """
    return _VIA_ADAPTER.validate_json(raw)
