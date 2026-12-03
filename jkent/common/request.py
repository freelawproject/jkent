"""The request half of the scraper/driver contract.

:class:`HTTPRequestParams` is the wire-level description (method, URL,
params, body); :class:`Request` wraps it with the driver's bookkeeping —
step, location, ancestry, priority, dedup key, via, incidental match.
The dedup-key hash and the URL re-quoting used by :meth:`Request.resolve_url`
live here too, as they have no other consumer. The authoring facade
(``jkent.data_types``) re-exports the public names.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import cached_property
from typing import (
    Annotated,
    Any,
    BinaryIO,
    Final,
    TypeVar,
    cast,
    overload,
)
from urllib.parse import quote, urlencode, urljoin, urlparse, urlunparse

from pydantic import ConfigDict, Field, PlainValidator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from jkent.common.coded_enum import CodedEnum
from jkent.common.decorator_metadata import DEFAULT_PRIORITY, TimeoutType
from jkent.common.headers import merge_headers
from jkent.common.incidental import Multiple, Singular
from jkent.common.response import Response
from jkent.common.via import (
    FieldValue,
    FormPlaceholder,
    ViaFormSubmit,
    ViaLink,
)
from jkent.contracts import ensure

__all__ = [
    "ARCHIVE_DEFAULT_PRIORITY",
    "CookiesType",
    "HTTPRequestParams",
    "HeadersType",
    "HttpMethod",
    "QueryParams",
    "Request",
    "RequestData",
    "SkipDeduplicationCheck",
    "TimeoutType",
    "VerifyType",
    "encode_body",
    "serialize_url_and_body",
]


class HttpMethod(CodedEnum):
    """HTTP methods supported by scrapers.

    A :class:`~jkent.common.coded_enum.CodedEnum`: handled in Python as the
    method name (so it still hashes, encodes, and compares against a literal
    the way the transports and cache-key hasher expect) and stored in the
    ``requests.method`` column as the integer in ``.code``.

    The codes are jkent's own, not anything the HTTP spec assigns — they are a
    storage detail and must not be renumbered. Nothing puts them on the wire.
    """

    GET = (1, "GET")
    OPTIONS = (2, "OPTIONS")
    POST = (3, "POST")
    PUT = (4, "PUT")
    DELETE = (5, "DELETE")
    PATCH = (6, "PATCH")
    HEAD = (7, "HEAD")


# Type aliases for complex parameter types
QueryParams = dict[str, Any] | list[tuple[str, Any]] | bytes | None


def _as_stream(value: Any) -> Any:
    """Pass a file-like body through unvalidated; reject anything else.

    The one arm of :data:`RequestData` that cannot be a plain annotation:
    ``BinaryIO`` is a protocol pydantic has no validator for, and a bare
    ``SkipValidation`` arm would make the *whole* union permissive again —
    every malformed body would be accepted as "a stream". The test is the
    one :func:`encode_body` itself applies, so exactly the bodies it can
    read are the bodies that validate.

    Args:
        value: The candidate body pydantic is validating.

    Returns:
        *value* unchanged, when it is file-like.

    Raises:
        ValueError: If *value* has no ``read``.
    """
    if hasattr(value, "read"):
        return value
    raise ValueError("not a file-like body")


#: A file-like request body, ducked typed.
StreamBody = Annotated[BinaryIO, PlainValidator(_as_stream)]

# Check StreamBody first so we don't accidentally exhaust a stream.
RequestData = Annotated[
    StreamBody | dict[str, Any] | list[tuple[str, Any]] | bytes | None,
    Field(union_mode="left_to_right"),
]
HeadersType = dict[str, str] | None
CookiesType = dict[str, str] | None

#: The one "nobody said" timeout, in seconds. A request whose ``timeout`` is
#: ``None`` takes its target step's ``@step(timeout=)``, then its transport's
#: timeout, and a transport built without one falls back to this — on every
#: wait, on every transport.
DEFAULT_TIMEOUT_S: float = 60.0
VerifyType = bool | str


@pydantic_dataclass(
    frozen=True, config=ConfigDict(arbitrary_types_allowed=True)
)
class HTTPRequestParams:
    """Parameters for an HTTP request, mirroring the requests library interface.

    :param method: HTTP method for the request: ``GET``, ``OPTIONS``, ``HEAD``,
        ``POST``, ``PUT``, ``PATCH``, or ``DELETE``.
    :param url: URL for the request.
    :param params: (optional) Dictionary, list of tuples or bytes to send
        in the query string for the request.
    :param data: (optional) Dictionary, list of tuples, bytes, or file-like
        object to send in the body of the request.
    :param json: (optional) A JSON serializable Python object to send in the
        body of the request. A request has one body: setting both ``data``
        and ``json`` raises.
    :param headers: (optional) Dictionary of HTTP Headers to send with the request.
    :param cookies: (optional) Dict of cookies to send with the request,
        added to the session's cookies for its URL (a request cookie wins
        over a session cookie of the same name). Transports diverge on how
        long they last, and this is not currently fixable: the HTTP
        transport sends them on this request and on its redirects to the
        same host only (and, after an https request, over https only), while
        a browser transport adds them to the browser's cookie jar, so
        every later request to that site from any worker sends them too,
        and the run saves them with the rest of the jar for the next run.
        A browser offers no per-request ``Cookie`` header (Playwright drops
        an override of it), and fetching the request outside the browser
        would lose the browser's fingerprint.
    :param timeout: (optional) How many seconds to wait for the server to send
        data before giving up, as a float, or a (connect timeout, read timeout) tuple.
        ``None`` (the default) defers to the target step's
        ``@step(timeout=)``, then to the transport's timeout
        (``DEFAULT_TIMEOUT_S`` when the transport was built without one); it
        never means "wait forever".
    :param verify: (optional) Either a boolean, in which case it controls whether
        we verify the server's TLS certificate, or a string, in which case it
        must be a path to a CA bundle to use. Defaults to ``True``.
    """

    method: HttpMethod
    url: str
    params: QueryParams = None
    data: RequestData = None
    json: Any = None
    headers: HeadersType = None
    cookies: CookiesType = None
    timeout: TimeoutType = None
    verify: VerifyType = True

    def __post_init__(self) -> None:
        """Reject a request with two bodies.

        Raises:
            ValueError: If both ``data`` and ``json`` are set.
        """
        if self.data is not None and self.json is not None:
            raise ValueError(
                "HTTPRequestParams sets both data and json; a request has "
                "one body"
            )


# Hex digits of a percent-escape, used when deciding whether a '%' starts
# one (see _encode_query_bytes and _requote_uri).
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _encode_query_bytes(params: bytes) -> str:
    """A raw-bytes query as the URL can carry it.

    The caller already encoded the query, so escapes it wrote (``%2F``)
    pass through untouched and so does every byte that is legal raw. Only
    the bytes that would change what the URL means are encoded:

    - ``#``, which would make everything after it the fragment — never
      sent on the wire, but still hashed into the dedup key, so two
      requests differing only past the ``#`` would be dispatched as two
      and come back identical;
    - a space or C0 control, which no transport can send raw;
    - a ``%`` that starts no escape, which would otherwise swallow the
      two characters after it on the next round-trip;
    - any byte above ASCII, encoded as the byte it is, so a
      legacy-charset query (cp1252, Shift-JIS) goes out as sent instead
      of failing to decode.

    Args:
        params: The already-encoded query bytes.

    Returns:
        The query as ASCII text, safe to append to a URL.
    """
    out = ""
    i = 0
    while i < len(params):
        byte = params[i]
        if byte == 0x25:  # '%'
            escape = params[i + 1 : i + 3].decode("ascii", "replace")
            if len(escape) == 2 and set(escape) <= _HEX_DIGITS:
                out += "%" + escape
                i += 3
                continue
            out += "%25"
            i += 1
            continue
        if byte <= 0x20 or byte >= 0x7F or byte == 0x23:  # ctrl/space, '#'
            out += f"%{byte:02X}"
        else:
            out += chr(byte)
        i += 1
    return out


def _fold_params_into_url(url: str, params: QueryParams) -> str:
    """*url* with *params* appended to its query, as the wire sends it.

    ``doseq=True``, so a list-valued key encodes as ``q=a&q=b`` like a
    browser, and pairs go out in the order given, duplicates included.
    Raw ``bytes`` are taken as an already-encoded query and only
    re-encoded where leaving a byte raw would change the URL's meaning
    (see :func:`_encode_query_bytes`).

    Args:
        url: The URL to append to; an existing query is kept.
        params: The query to fold in, as pairs, a mapping, or raw bytes.

    Returns:
        The URL with the combined query.
    """
    if not params:
        return url
    parsed = urlparse(url)
    if isinstance(params, bytes):
        query = _encode_query_bytes(params)
    else:
        query = urlencode(params, doseq=True)
    if parsed.query:
        query = parsed.query + "&" + query
    # urlparse/urlunparse are AnyStr-typed; with a str url and str query
    # the result is always str, but the checker widens it to str | bytes.
    return cast(str, urlunparse(parsed._replace(query=query)))


def encode_body(data: RequestData) -> tuple[bytes | None, bool]:
    """``data`` as the queue stores it: ``(body, body_is_form)``.

    Raw bytes pass through verbatim (even ``b""``) with the flag False, and
    a seekable file-like body is read to bytes the same way. A truthy dict
    or pair list is JSON-encoded with the flag True, a value JSON cannot
    spell by its ``str``. Falsy non-bytes data
    (``None``, ``{}``, ``[]``) is no body at all.

    Args:
        data: The request body as the caller spelled it.

    Returns:
        The bytes to store and the flag saying whether they are a
        form/JSON encoding rather than a verbatim body.

    Raises:
        TypeError: for a non-seekable file-like body, which cannot be read
            without consuming it.
    """
    if isinstance(data, bytes):
        return data, False
    if hasattr(data, "read"):
        stream = cast(BinaryIO, data)
        if not stream.seekable():
            raise TypeError(
                "a non-seekable file-like request body cannot be queued; "
                "pass its bytes instead"
            )
        position = stream.tell()
        content = stream.read()
        stream.seek(position)
        return content, False
    if data:
        return json.dumps(data, default=str).encode(), True
    return None, False


def serialize_url_and_body(
    http_request: HTTPRequestParams,
) -> tuple[str, bytes | None]:
    """The ``(url, body)`` the run database stores for *http_request*.

    Query params are folded into the URL (see :func:`_fold_params_into_url`)
    and the body is :func:`encode_body`'s. The queue's write path and
    replay's fallback-key derivation both go through this function.

    Args:
        http_request: The request parameters to flatten.

    Returns:
        The stored URL and the encoded body (``None`` for no body).
    """
    return (
        _fold_params_into_url(http_request.url, http_request.params),
        encode_body(http_request.data)[0],
    )


_K = TypeVar("_K")
_V = TypeVar("_V")
_T = TypeVar("_T")


@overload
def _sorted_if_dict(value: dict[_K, _V]) -> dict[_K, _V]: ...


@overload
def _sorted_if_dict(value: _T) -> _T: ...


def _sorted_if_dict(value: Any) -> Any:
    """A dict's items in name order; anything else unchanged.

    A dict's names are unique, so the order only reflects insertion;
    a pair list's order is part of the request and is left alone.

    Args:
        value: A ``params``/``data`` payload, or ``None``.

    Returns:
        The dict's items sorted by name, or *value* unchanged.
    """
    if isinstance(value, dict):
        return dict(sorted(value.items(), key=lambda item: str(item[0])))
    return value


def _generate_deduplication_key(request_params: HTTPRequestParams) -> str:
    """SHA256 of the request as the queue stores it.

    The key hashes the method, the URL with params folded in, the encoded
    body with its JSON flag, and the ``json`` payload — the same fields the
    stored row carries, so two spellings of one stored request (a query in
    the URL or in ``params``) share a key. Dict ``params``/``data`` are
    taken in name order; pair lists as given, duplicates included. The parts
    are joined as a JSON array, so no part can shift the boundary of
    another.

    ``sort_keys`` reaches the nested dicts of a ``json`` payload (the
    array's own order is positional), and ``default`` is
    :func:`encode_body`'s, so a value JSON has no spelling for keys by its
    ``str`` in a ``json=`` payload the way it does in ``data=`` rather
    than raising.

    Args:
        request_params: The request to key.

    Returns:
        The hex digest the queue dedups on.
    """
    url = _fold_params_into_url(
        request_params.url, _sorted_if_dict(request_params.params)
    )
    body, body_is_form = encode_body(_sorted_if_dict(request_params.data))
    identity = json.dumps(
        [
            request_params.method.value,
            url,
            None if body is None else body.hex(),
            body_is_form,
            request_params.json,
        ],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


# Characters that never need percent-encoding (RFC 3986 unreserved set).
# Escapes of these are safe to decode during normalization; escapes of
# anything else (delimiters like %26 / %2F, non-ASCII bytes) must be
# preserved verbatim or the URL's meaning changes.
_UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)
# Reserved/sub-delim characters left raw when re-quoting a full URL,
# plus '%' so the escapes preserved above pass through untouched.
_REQUOTE_SAFE = "!#$%&'()*+,/:;=?@[]~"


def _requote_uri(uri: str) -> str:
    """Normalize a URL's percent-encoding without changing its meaning.

    Decodes escapes of unreserved characters (``%41`` → ``A``), keeps
    every other escape verbatim, percent-encodes stray ``%`` that don't
    start a valid escape, then quotes any remaining unsafe characters
    (spaces, non-ASCII). Idempotent, and — unlike a blanket
    unquote/quote round-trip — never turns an encoded delimiter such as
    ``%26`` into a live one.

    Args:
        uri: The URL to normalize.

    Returns:
        The same URL with its percent-encoding in canonical form.
    """
    out: list[str] = []
    i = 0
    while i < len(uri):
        char = uri[i]
        if char == "%":
            hex_pair = uri[i + 1 : i + 3]
            if len(hex_pair) == 2 and set(hex_pair) <= _HEX_DIGITS:
                decoded = chr(int(hex_pair, 16))
                if decoded in _UNRESERVED:
                    out.append(decoded)
                else:
                    out.append("%" + hex_pair)
                i += 3
                continue
            # Stray '%' that doesn't start an escape: encode it.
            out.append("%25")
            i += 1
            continue
        out.append(char)
        i += 1
    return quote("".join(out), safe=_REQUOTE_SAFE)


def _unwrap(value: Any) -> Any:
    """The resolver a :class:`FormPlaceholder` wraps, else ``value`` itself.

    Returns:
        What to await for ``value``, or ``value`` when it is no placeholder.
    """
    return value.resolver if isinstance(value, FormPlaceholder) else value


class SkipDeduplicationCheck(Enum):
    """Sentinel for ``deduplication_key`` that skips the dedup check.

    Pass the member — ``deduplication_key=SkipDeduplicationCheck.SKIP`` — so
    the request opts out of deduplication entirely.
    """

    SKIP = auto()


# Default priority for archive (file download) requests: downloads jump
# the queue because stale server-side state expires quickly.
ARCHIVE_DEFAULT_PRIORITY: Final = 1


@dataclass(frozen=True)
class Request:
    """Unified request type for all scraper navigation patterns.

    Provides common functionality for URL resolution and HTTP parameters.
    Each request tracks its current_location and request ancestry.

    Controls behavior via boolean flags:
    - Default (nonnavigating=False, archive=False): Navigating request.
      Updates current_location when resolved. Supports speculation.
    - nonnavigating=True: Fetches data without changing current_location.
      Useful for API calls that provide supplementary data.
    - archive=True: Downloads and archives files. Preserves current_location.
      The driver returns an ArchiveResponse whose ``file_url`` holds the
      local filesystem path, injected into steps as ``local_filepath``.

    Attributes:
        request: HTTP request parameters (URL, method, headers, etc.).
        step: The method name to call with the Response, or a Callable.
                     When a Callable is provided, the @step decorator will automatically
                     resolve it to the function's name.
        current_location: The URL context for resolving relative URLs.
        parent_request: The immediate parent request that led to this one,
                        or None for entry requests.
        accumulated_data: Data collected across the request chain.
        priority: Priority for request queue ordering (lower = higher
                  priority). None means "unset": the request inherits the
                  target step's priority, archive requests default to
                  ARCHIVE_DEFAULT_PRIORITY, and the queue falls back to
                  DEFAULT_PRIORITY (see effective_priority). An explicit
                  value — including an explicit 9 — is always kept.
        deduplication_key: Key for deduplication. Requests with the same key will be
            resolved once, subsequent requests with the same key will be pruned. None
            (the default) means a hash of the method, url and data, computed from the
            request as finally resolved (see effective_deduplication_key). If you want
            "the same" request to be processed multiple times, you can pass different
            values here that embed some part of the context (as a string —
            any other type raises), or you can pass
            ``SkipDeduplicationCheck.SKIP`` to opt out.
        permanent: Persistent data (cookies, headers) that flows through the request chain.
        is_speculative: Whether this request is speculative (probing for content existence).
        speculation_tracking_id: Row id of the ``speculation_tracking`` entry for
                       the template that generated this request. The tracking row
                       is created before its probes are enqueued, so the id is
                       known by the time the request is built. None for
                       non-speculative requests.
        speculative_index: The integer passed to ``Speculative.from_int()`` to
                       build this probe — where it sits in the template's
                       sequence. None for non-speculative requests.
        via: Optional description of how the request was produced (ViaLink, ViaFormSubmit).
             Enables the Playwright driver to replay the browser action. HTTP driver ignores.
        incidental: Optional :class:`IncidentalMatch` (``Singular``/``Multiple``)
             selecting a sub-request captured by this request's *parent*
             navigation to promote into this request's Response. When set, the
             request does NOT navigate — the Playwright transport resolves it by
             matching against the parent's captured incidentals. Browser-only:
             the HTTP transport raises, since it captures no incidentals. Such a
             promoted response is not independently re-fetchable, so these
             requests are treated as non-reseedable.
        rate_limit: Which of the scraper's rate-limit lanes gates this
             request, by name (see :mod:`jkent.common.rate_limits`). None
             means the default lane (the scraper's ``rate_limits``), unless
             the target step declares one with ``@step(rate_limit=...)``,
             which an unset value inherits the way ``priority`` does.
             ``"none"`` (:data:`~jkent.common.rate_limits.NO_RATE_LIMIT`)
             is never throttled — for time-sensitive fetches off the scraped
             origin, such as presigned download links that expire. Any other
             name must appear in the scraper's ``named_rate_limits``; an
             unknown one fails at enqueue.
        reseedable: Tri-state marker for whether this request is safe to re-seed in isolation.
             True = stateless; can be re-fetched standalone. False = depends on server-mirrored
             client state (session, ViewState, CSRF token). None = unspecified.
             Consumed by replay tooling to choose how far up the parent chain
             to walk when re-seeding errored subtrees.
        nonnavigating: If True, does not update current_location.
        archive: If True, downloads and archives the file.
        expected_type: Optional file type hint for archive requests ("pdf", "audio", etc.).
    """

    request: HTTPRequestParams
    step: str | Callable[..., Any] = ""
    current_location: str = ""
    parent_request: Request | None = None
    accumulated_data: dict[str, Any] = field(default_factory=dict)
    priority: int | None = None
    deduplication_key: str | SkipDeduplicationCheck | None = None
    permanent: dict[str, Any] = field(default_factory=dict)
    is_speculative: bool = False
    speculation_tracking_id: int | None = None
    speculative_index: int | None = None
    via: ViaLink | ViaFormSubmit | None = None
    incidental: Singular | Multiple | None = None
    rate_limit: str | None = None
    reseedable: bool | None = None
    nonnavigating: bool = False
    archive: bool = False
    expected_type: str | None = None

    def __post_init__(self) -> None:
        """Deep copy accumulated_data and permanent to prevent unintended sharing.

        When a scraper yields multiple requests from the same method, they might
        share the same accumulated_data dict. Without deep copy, mutations in one
        branch would affect sibling branches. This is critical for correctness.

        Example problem without deep copy::

            shared_data = {"case_name": "Ant v. Bee"}
            yield Request(url="/detail/1", accumulated_data=shared_data)
            yield Request(url="/detail/2", accumulated_data=shared_data)
            # If detail/1 mutates the dict, detail/2 sees the mutation - BUG!

        The deep copy ensures each request gets its own independent copy of the data.
        """
        assert self.step and self.step != "", "Request made without step"
        # If archive=True and the author didn't choose a priority, default
        # to the higher archive priority for file downloads. An explicit
        # priority — even 9 — is kept.
        if self.archive and self.priority is None:
            object.__setattr__(self, "priority", ARCHIVE_DEFAULT_PRIORITY)

        # Since the dataclass is frozen, we need to use object.__setattr__
        object.__setattr__(
            self, "accumulated_data", deepcopy(self.accumulated_data)
        )
        object.__setattr__(self, "permanent", deepcopy(self.permanent))

        if self.permanent:
            new_request = self._merge_permanent_into_request()
            object.__setattr__(self, "request", new_request)

    @property
    def effective_priority(self) -> int:
        """The priority the queue should use.

        Resolves an unset (None) priority to DEFAULT_PRIORITY; explicit
        priorities are returned as-is.
        """
        if self.priority is None:
            return DEFAULT_PRIORITY
        return self.priority

    @cached_property
    def effective_deduplication_key(self) -> str | None:
        """The key the queue deduplicates on, or None to never deduplicate.

        An unset (None) key is hashed from the request as it stands, so a
        request whose URL or form values are resolved later (``resolve_from``,
        ``resolve_deferred_fields``) is keyed by the resolved values: both
        return a *new* Request, so the hash is cached per instance rather
        than recomputed on every read (the queue reads it at least twice,
        and a file-like body is read through to hash it).
        ``SkipDeduplicationCheck.SKIP`` yields None — the only value that
        does, so None here means "never deduplicate" and nothing else.
        Explicit keys are returned as-is.

        Raises:
            TypeError: for a key that is neither a string nor the sentinel.
                An int docket id or a date would otherwise return None and
                silently turn deduplication *off* for a request that asked
                for a narrower identity.
        """
        if self.deduplication_key is None:
            return _generate_deduplication_key(self.request)
        if isinstance(self.deduplication_key, str):
            return self.deduplication_key
        if self.deduplication_key is SkipDeduplicationCheck.SKIP:
            return None
        raise TypeError(
            "deduplication_key must be a str, None, or "
            "SkipDeduplicationCheck.SKIP; got "
            f"{type(self.deduplication_key).__name__}"
        )

    def _merge_permanent_into_request(self) -> HTTPRequestParams:
        """Merge permanent headers and cookies into the HTTPRequestParams.

        Returns:
            A new HTTPRequestParams with permanent data merged in.
        """
        req = self.request
        merged_headers: dict[str, str] | None = None
        merged_cookies: CookiesType = None
        # Merge headers. Permanent values are the base; an explicit
        # per-request header for the same name overrides the permanent one
        # by the transports' rule (case-insensitive, one value per name),
        # so the request carries the header set that reaches the wire.
        if "headers" in self.permanent:
            merged_headers = merge_headers(
                self.permanent["headers"], req.headers
            )
        else:
            merged_headers = req.headers

        # Merge cookies (only if both are dicts). Same precedence as
        # headers: permanent is the base, the per-request cookie wins.
        if "cookies" in self.permanent:
            if req.cookies is None:
                merged_cookies = dict(self.permanent["cookies"])
            elif isinstance(req.cookies, dict):
                merged_cookies = dict(self.permanent["cookies"])
                merged_cookies.update(req.cookies)
        else:
            merged_cookies = req.cookies

        return replace(req, headers=merged_headers, cookies=merged_cookies)

    @ensure(
        lambda result, current_location: (  # pyrefly: ignore[implicit-any-lambda]
            not urlparse(current_location).scheme
            or urlparse(result).scheme != ""
        ),
        "resolving against an absolute location yields an absolute URL",
    )
    def resolve_url(self, current_location: str) -> str:
        """Resolve the URL against the current location.

        Uses urllib.parse.urljoin to handle both relative and absolute URLs:
        - Absolute URLs (http://..., https://...) are returned unchanged
        - Relative URLs are resolved against current_location

        Args:
            current_location: The current page URL.

        Returns:
            The absolute URL.
        """
        # Normalize URL encoding. _requote_uri only decodes escapes of
        # unreserved characters and only encodes characters that are
        # invalid raw, so already-encoded URLs aren't double-encoded and
        # encoded delimiters (%26, %2F, %3D) keep their meaning.
        return urljoin(current_location, _requote_uri(self.request.url))

    def resolve_request_from(
        self, context: Response | Request
    ) -> tuple[HTTPRequestParams, str, Request]:
        """Resolve this request's URL against a response or parent request.

        Args:
            context: The response this request was yielded from, or the
                originating request.

        Returns:
            The request parameters with an absolute URL, the location they
            were resolved against, and the parent request.
        """
        if isinstance(context, Response):
            # Response from a Request - use its URL
            resolved_location = context.url
            parent_request = context.request
        else:
            # Request - use its current_location
            resolved_location = context.current_location
            parent_request = context
        return (
            replace(self.request, url=self.resolve_url(resolved_location)),
            resolved_location,
            parent_request,
        )

    def resolve_from(self, context: Response | Request) -> Request:
        """Create a new request with URL resolved from a Response or Request.

        - If context is a Response, use the response's URL as current_location
        - If context is a Request, use its current_location
        - accumulated_data is carried forward from the new request (self)

        Args:
            context: Response from a previous request or the originating Request.

        Returns:
            A new Request with resolved URL and updated context.
        """
        request, location, parent = self.resolve_request_from(context)
        # Merge permanent data - parent's permanent + this request's
        # permanent. "headers" and "cookies" merge by inner key (child wins
        # on conflicts): a child adding X-Requested-With must not silently
        # drop the chain's Authorization header. Header names are
        # case-insensitive; cookie names are not.
        merged_permanent = {**parent.permanent, **self.permanent}
        parent_headers = parent.permanent.get("headers")
        child_headers = self.permanent.get("headers")
        if isinstance(parent_headers, dict) and isinstance(
            child_headers, dict
        ):
            merged_permanent["headers"] = merge_headers(
                parent_headers, child_headers
            )
        parent_cookies = parent.permanent.get("cookies")
        child_cookies = self.permanent.get("cookies")
        if isinstance(parent_cookies, dict) and isinstance(
            child_cookies, dict
        ):
            merged_permanent["cookies"] = {**parent_cookies, **child_cookies}
        return replace(
            self,
            request=request,
            current_location=location,
            parent_request=parent,
            permanent=merged_permanent,
        )

    async def resolve_deferred_fields(self) -> Request:
        """Await any :data:`FieldResolver` values in this request's form data.

        A resolver (zero-arg async callable) can stand in for a field value
        in ``Form.submit`` data — and hence in the HTTP ``params``/``data``
        and ``ViaFormSubmit.field_data`` — so a scraper can fetch the value
        from an external service (e.g. an image-captcha solver). The driver
        awaits them here, when the yielded request is enqueued, so only
        concrete values reach serialization and the transports.

        ``Form.submit`` places the same value in both the HTTP payload and
        ``field_data``, so each distinct resolver is awaited once and its
        result substituted everywhere — the HTTP and browser transports must
        submit identical data.

        ``Form.submit`` can stand a resolver in at several places under one
        name, as a :class:`FormPlaceholder`: each control of a name rendered
        more than once, then one place for what is left over. A list result
        is spread across them, one value per place in order, with the last
        place taking the rest; a place left without a value is dropped,
        except the first, which keeps an empty result. A string result
        takes the first place. A bare resolver in a caller's own pairs is
        replaced by its whole result wherever it appears.

        Returns:
            ``self`` when there is nothing to resolve; otherwise a new
            Request carrying the resolved values.

        Raises:
            TypeError: If a resolver is not a zero-arg async callable, or
                returns something other than a string or list of strings.
        """
        values: list[Any] = []
        for payload in (self.request.params, self.request.data):
            if isinstance(payload, dict):
                values.extend(payload.values())
            elif isinstance(payload, list):
                values.extend(pair[1] for pair in payload)
        if isinstance(self.via, ViaFormSubmit):
            values.extend(pair[1] for pair in self.via.field_data)

        pending = {id(fn): fn for fn in map(_unwrap, values) if callable(fn)}
        if not pending:
            return self

        resolved: dict[int, FieldValue] = {}
        for key, fn in pending.items():
            out = fn()
            if not inspect.isawaitable(out):
                raise TypeError(
                    f"field resolver {fn!r} must be a zero-arg async "
                    f"callable; calling it returned "
                    f"{type(out).__name__} instead of an awaitable"
                )
            value = await out
            if not (
                isinstance(value, str)
                or (
                    isinstance(value, list)
                    and all(isinstance(item, str) for item in value)
                )
            ):
                raise TypeError(
                    f"field resolver {fn!r} must return str | list[str], "
                    f"got {type(value).__name__}"
                )
            resolved[key] = value

        def concrete(value: Any) -> Any:
            return resolved[id(_unwrap(value))] if callable(value) else value

        def placed(value: Any) -> bool:
            return isinstance(value, FormPlaceholder)

        def substitute(d: dict[str, Any]) -> dict[str, Any]:
            return {name: concrete(value) for name, value in d.items()}

        def spread(pairs: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
            # How many places each resolver has under each name, so its
            # last place can take what is left over.
            places = Counter(
                (name, id(value)) for name, value in pairs if placed(value)
            )
            seen: Counter[tuple[str, int]] = Counter()
            out: list[tuple[str, Any]] = []
            for name, value in pairs:
                if not placed(value):
                    out.append((name, concrete(value)))
                    continue
                key = (name, id(value))
                result = resolved[id(value.resolver)]
                place = seen[key]
                seen[key] += 1
                if isinstance(result, str):
                    if place == 0:
                        out.append((name, result))
                elif place == places[key] - 1:
                    if place == 0 or result[place:]:
                        out.append((name, result[place:]))
                elif place < len(result):
                    out.append((name, result[place]))
                elif place == 0:
                    out.append((name, []))
            return out

        def substitute_payload(payload: Any) -> Any:
            if isinstance(payload, dict):
                return substitute(payload)
            if isinstance(payload, list):
                return spread(payload)
            return payload

        new_params = replace(
            self.request,
            params=substitute_payload(self.request.params),
            data=substitute_payload(self.request.data),
        )
        new_via = self.via
        if isinstance(new_via, ViaFormSubmit):
            # A via is a pydantic model, not a dataclass — model_copy is its
            # frozen-safe `replace`.
            new_via = new_via.model_copy(
                update={"field_data": substitute_payload(new_via.field_data)}
            )

        return replace(self, request=new_params, via=new_via)

    def speculative(self, tracking_id: int, spec_id: int) -> Request:
        """Create a speculative copy of this request.

        Returns a new Request with is_speculative=True pointing at the
        ``speculation_tracking`` row of the template that produced it.

        Args:
            tracking_id: Row id of the template's ``speculation_tracking``
                entry, which the driver upserts before seeding its probes.
            spec_id: The integer ID from the Speculative.from_int() call.

        Returns:
            A new Request with speculation fields set.
        """
        return replace(
            self,
            is_speculative=True,
            speculation_tracking_id=tracking_id,
            speculative_index=spec_id,
        )
