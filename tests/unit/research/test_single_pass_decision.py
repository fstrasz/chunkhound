"""Synthesis is sized on the chunks it sends, not on the files they came from."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from chunkhound.services.research.shared.models import SINGLE_PASS_MAX_SOURCE_TOKENS
from chunkhound.services.research.v1.pluggable_research_service import (
    PluggableResearchService,
)
from tests.fixtures.fake_providers import FakeEmbeddingProvider
from tests.unit.research.conftest import FakeEmbeddingManager

PATHS = ["src/a.py", "src/b.py", "src/c.py"]
CHARS_PER_ESTIMATED_TOKEN = 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_share", "expected_stages"),
    [(0.9, ["single"]), (1.1, ["map", "map", "map", "reduce"])],
    ids=["chunks-fit", "chunks-over-ceiling"],
)
async def test_chunk_tokens_choose_single_pass_or_map_reduce(
    source_share: float,
    expected_stages: list[str],
    capturing_llm_manager: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, llm = capturing_llm_manager
    llm._responses = {"": "An answer long enough to pass validation. " * 5}
    embedded: list[str] = []
    embedder = FakeEmbeddingProvider()
    embed_batch = embedder.embed_batch

    async def record_embed(texts: list[str], *args: Any, **kwargs: Any) -> Any:
        embedded.extend(texts)
        return await embed_batch(texts, *args, **kwargs)

    monkeypatch.setattr(embedder, "embed_batch", record_embed)

    # Every file is near the 50k cluster bound, so the files alone never fit one
    # cluster; only the size of the chunks differs between the two cases.
    files = {path: "f" * 45_000 * CHARS_PER_ESTIMATED_TOKEN for path in PATHS}
    chunk_chars = int(
        SINGLE_PASS_MAX_SOURCE_TOKENS
        * CHARS_PER_ESTIMATED_TOKEN
        * source_share
        / len(PATHS)
    )
    chunks = [
        {
            "chunk_id": index,
            "file_path": path,
            "content": "c" * chunk_chars,
            "start_line": 1,
            "end_line": 9,
            "score": 1.0,
        }
        for index, path in enumerate(PATHS, 1)
    ]

    async def explore(**_: Any) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
        return chunks, {}, files

    service = PluggableResearchService(
        database_services=cast(Any, SimpleNamespace(provider=None)),
        embedding_manager=cast(Any, FakeEmbeddingManager(embedder)),
        llm_manager=manager,
        exploration_strategy=cast(Any, SimpleNamespace(name="fake", explore=explore)),
    )

    async def initial_search(*_: Any, **__: Any) -> list[dict[str, Any]]:
        return chunks

    monkeypatch.setattr(service, "_unified_search", initial_search)

    await service.deep_research("How does it work?")

    synthesis = [call for call in llm.calls if "c" * 100 in str(call["prompt"])]
    stages = [
        "map" if "subset of sources" in str(call["system"]) else "single"
        for call in synthesis
    ]
    stages += [
        "reduce" for call in llm.calls if "cluster analyses" in str(call["system"])
    ]
    assert stages == expected_stages
    assert bool(embedded) == ("map" in expected_stages)
