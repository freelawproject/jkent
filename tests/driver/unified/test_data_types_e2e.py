"""Unified-driver ports of the data-type integration suites.

The ``tests/data_types`` modules originally paired their data-type tests
with SyncDriver integration runs. Those driver halves were rewritten here
against ``ScrapeRun`` + ``HttpxTransport`` (the data-type halves stayed in
``tests/data_types``, driver-free). Coverage ported:

- navigating pipeline: list → detail fan-out, all cases parsed with full
  field integrity (was ``test_navigating_request.py``)
- non-navigating pipeline: detail pages fetch supplementary API data
  (was ``test_nonnavigating_request.py``)
- archive pipeline: PDF/MP3 downloads land in storage with the right
  content, results carry the local path + the download URL
  (was ``test_archive_request.py``)
- accumulated_data flows across a three-page chain
  (was ``test_accumulated_data.py``)
- permanent headers/cookies actually go out over the wire and are
  inherited down the chain — asserted via the mock server's ``/echo``
  endpoint, where the old suite only asserted chain completion
  (was ``test_permanent_data.py``)
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

from jkent.common.decorators import entry, step
from jkent.data_types import (
    BaseScraper,
    HttpMethod,
    HTTPRequestParams,
    ParsedData,
    Request,
    Response,
    ScraperYield,
)
from jkent.driver.archive_handler import (
    AsyncStreamingArchiveHandler,
    LocalAsyncStreamingArchiveHandler,
)
from jkent.driver.unified_driver.wiring import RunConfig
from tests.driver.unified.scrape_runs import completed_scrape
from tests.mock_server import CASES
from tests.scraper.example.bug_court import (
    BugCourtScraper,
    BugCourtScraperWithAPI,
    BugCourtScraperWithArchive,
)
from tests.scraper.example.bug_court_accumulated_data import (
    BugCourtScraperWithAccumulatedData,
)


async def _run_scrape(
    scraper: BaseScraper[Any],
    db_path: Path,
    *,
    archive_handler: AsyncStreamingArchiveHandler | None = None,
) -> list[dict[str, Any]]:
    """Drive a full ScrapeRun and return everything that reached on_data."""
    async with completed_scrape(
        scraper,
        db_path,
        config=RunConfig(num_workers=2, rate_limited=False),
        archive_handler=archive_handler,
    ) as (_, results):
        return results


# --- Navigating pipeline (was test_navigating_request.py) ----------------


async def test_navigating_pipeline_preserves_data_integrity(
    server_url: str, tmp_path: Path
) -> None:
    """The driver shall fan out list → detail and parse every case once,
    and every field parsed from a detail page shall survive the pipeline."""
    scraper = BugCourtScraper()
    scraper.BASE_URL = server_url

    results = await _run_scrape(scraper, tmp_path / "run.db")

    # Checked before keying by docket, which would collapse a duplicate.
    assert len(results) == len(CASES)
    results_by_docket = {r["docket"]: r for r in results}

    for case in CASES:
        result = results_by_docket[case.docket]
        assert result["case_name"] == case.case_name
        assert result["plaintiff"] == case.plaintiff
        assert result["defendant"] == case.defendant
        assert result["date_filed"] == case.date_filed.isoformat()
        assert result["case_type"] == case.case_type
        assert result["status"] == case.status
        assert result["judge"] == case.judge
        assert result["summary"] == case.summary


# --- Non-navigating pipeline (was test_nonnavigating_request.py) ---------


async def test_nonnavigating_pipeline_merges_api_data(
    server_url: str, tmp_path: Path
) -> None:
    """The driver shall fetch supplementary API data and merge it per case."""
    scraper = BugCourtScraperWithAPI()
    scraper.BASE_URL = server_url

    results = await _run_scrape(scraper, tmp_path / "run.db")

    assert len(results) == len(CASES)
    results_by_docket = {r["docket"]: r for r in results}
    assert set(results_by_docket) == {c.docket for c in CASES}

    for case in CASES:
        result = results_by_docket[case.docket]
        # Every field comes from the API response; the detail page only
        # supplies the docket for the API URL.
        assert result["case_name"] == case.case_name
        assert result["judge"] == case.judge
        # API-only metadata merged onto the *right* case, not a constant.
        metadata = result["api_metadata"]
        assert metadata["jurisdiction"] == "BUG"
        assert metadata["case_number_normalized"] == case.docket.replace(
            "-", ""
        )
        assert metadata["last_updated"] == case.date_filed.isoformat()


# --- Archive pipeline (was test_archive_request.py) -----------------------


async def test_archive_pipeline_downloads_files(
    server_url: str, tmp_path: Path
) -> None:
    """Archive requests shall download PDF/MP3 files into local storage, and
    archived results shall record the request-chain download URL."""
    scraper = BugCourtScraperWithArchive()
    scraper.BASE_URL = server_url
    storage_dir = tmp_path / "archive_storage"

    results = await _run_scrape(
        scraper,
        tmp_path / "run.db",
        archive_handler=LocalAsyncStreamingArchiveHandler(storage_dir),
    )

    # Keyed by download URL, so each case's file is checked against that
    # case: one file reused for every case, or files crossed between
    # cases, fails the content check.
    file_paths: list[Path] = []

    opinions = {r["download_url"]: r for r in results if "opinion_file" in r}
    opinion_cases = [c for c in CASES if c.has_opinion]
    assert set(opinions) == {
        f"{server_url}/opinions/{c.docket}.pdf" for c in opinion_cases
    }
    for case in opinion_cases:
        result = opinions[f"{server_url}/opinions/{case.docket}.pdf"]
        # The file is fetched from the case's detail page, so the docket the
        # step reads off its location is the case's own.
        assert result["docket"] == case.docket
        file_path = Path(result["opinion_file"])
        assert storage_dir in file_path.parents
        content = file_path.read_bytes()
        assert content.startswith(b"%PDF")
        assert case.case_name.encode() in content
        file_paths.append(file_path)

    oral_arguments = {
        r["download_url"]: r for r in results if "oral_argument_file" in r
    }
    oral_argument_cases = [c for c in CASES if c.has_oral_argument]
    assert set(oral_arguments) == {
        f"{server_url}/oral-arguments/{c.docket}.mp3"
        for c in oral_argument_cases
    }
    for case in oral_argument_cases:
        result = oral_arguments[
            f"{server_url}/oral-arguments/{case.docket}.mp3"
        ]
        assert result["docket"] == case.docket
        file_path = Path(result["oral_argument_file"])
        assert storage_dir in file_path.parents
        content = file_path.read_bytes()
        # MP3 sync word
        assert content.startswith(b"\xff\xfb")
        assert case.case_name.encode() in content
        file_paths.append(file_path)

    assert len(set(file_paths)) == len(file_paths)


# --- accumulated_data flow (was test_accumulated_data.py) -----------------


async def test_accumulated_data_flows_through_three_pages(
    server_url: str, tmp_path: Path
) -> None:
    """accumulated_data shall flow appeals list → appeals detail → trial,
    carrying each page's fields through without later pages clobbering them."""
    scraper = BugCourtScraperWithAccumulatedData()
    scraper.BASE_URL = server_url

    results = await _run_scrape(scraper, tmp_path / "run.db")

    # One combined record per appeals-court case in the fixture.
    appeals = [c for c in CASES if c.court_level == "appeals"]
    assert len(results) == len(appeals)

    cases_by_docket = {c.docket: c for c in CASES}
    results_by_trial = {r["trial_docket"]: r for r in results}
    assert set(results_by_trial) == {a.trial_court_docket for a in appeals}

    for appeal in appeals:
        assert appeal.trial_court_docket is not None
        trial = cases_by_docket[appeal.trial_court_docket]
        result = results_by_trial[appeal.trial_court_docket]

        # From the appeals list page (survived two further hops).
        assert result["case_name"] == appeal.case_name
        # From the appeals detail page (label-prefixed in the fixture HTML).
        assert appeal.docket in result["appeals_docket"]
        assert appeal.judge in result["appeals_judge"]
        # From the trial court page — the correctly-linked trial case.
        assert result["trial_docket"] == trial.docket
        assert result["trial_judge"] == trial.judge
        assert result["plaintiff"] == trial.plaintiff
        assert result["defendant"] == trial.defendant
        assert result["case_type"] == trial.case_type
        # The appeals and trial judges differ, so finding both proves the
        # trial page enriched the chain without clobbering the appeals-level
        # data it inherited.
        assert appeal.judge != trial.judge


# --- permanent data over the wire (was test_permanent_data.py) ------------
#
# The data-type merge semantics are pinned driver-free in
# tests/data_types/test_permanent_data.py; here we prove the merged
# headers/cookies actually reach the server, via the /echo endpoint.


class _PermanentChainScraper(BaseScraper[dict[str, Any]]):
    """entry → set permanent on hop 1 → hop 2 inherits it implicitly."""

    base = "http://127.0.0.1"

    @entry(dict)
    def start(self) -> Generator[Request, None, None]:
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=f"{self.base}/test"
            ),
            step="parse_entry",
        )

    @step
    def parse_entry(
        self, response: Response
    ) -> Generator[Request, None, None]:
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=f"{self.base}/echo/first"
            ),
            step="parse_first",
            permanent={
                "headers": {"Authorization": "Bearer token123"},
                "cookies": {"session": "xyz789"},
            },
        )

    @step
    def parse_first(
        self, json_content: dict[str, Any], response: Response
    ) -> Generator[ScraperYield[dict[str, Any]], None, None]:
        yield ParsedData(data={"hop": "first", "echo": json_content})
        # No permanent here — the next hop must inherit the parent's.
        yield Request(
            request=HTTPRequestParams(
                method=HttpMethod.GET, url=f"{self.base}/echo/second"
            ),
            step="parse_second",
        )

    @step
    def parse_second(
        self, json_content: dict[str, Any]
    ) -> Generator[ParsedData[dict[str, Any]], None, None]:
        yield ParsedData(data={"hop": "second", "echo": json_content})


async def test_permanent_data_reaches_the_server_and_is_inherited(
    server_url: str, tmp_path: Path
) -> None:
    """permanent headers/cookies shall be sent on the request that set them
    and on descendant requests that never mention them."""
    scraper = _PermanentChainScraper()
    scraper.base = server_url

    results = await _run_scrape(scraper, tmp_path / "run.db")

    # Checked before keying by hop, which would collapse a duplicate result.
    assert len(results) == 2
    echoes = {r["hop"]: r["echo"] for r in results}
    assert set(echoes) == {"first", "second"}
    for hop in ("first", "second"):
        headers = echoes[hop]["headers"]
        cookies = echoes[hop]["cookies"]
        assert headers["authorization"] == "Bearer token123", hop
        assert cookies["session"] == "xyz789", hop
