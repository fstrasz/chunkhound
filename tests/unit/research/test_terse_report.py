"""The research report stays short: one shape, and only the sources it cites."""

import pytest

from chunkhound.interfaces.llm_provider import LLMResponse
from chunkhound.services.research import SynthesisEngine
from chunkhound.services.research.shared.models import ResearchContext
from tests.fixtures.fake_providers import FakeEmbeddingProvider
from tests.unit.research.conftest import FakeParent


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["single", "reduce"])
async def test_report_has_terse_format_and_lists_only_cited_sources(
    stage, capturing_llm_manager, monkeypatch
):
    manager, llm = capturing_llm_manager
    engine = SynthesisEngine(
        manager,
        database_services=object(),
        parent_service=FakeParent(FakeEmbeddingProvider()),
    )
    files = {"cited.py": "x = 1", "unused.py": "y = 2"}
    chunks = [
        {"file_path": path, "content": text, "start_line": 1, "end_line": 1}
        for path, text in files.items()
    ]
    context = ResearchContext(root_query="What sets x?")
    budgets = {"output_tokens": 10_000}
    systems = []

    async def report(citation: str) -> str:
        async def complete(prompt, system=None, **kwargs):
            systems.append(system)
            return LLMResponse(
                content=f"x is set at module load {citation}. " * 5,
                tokens_used=10,
                model="fake",
                finish_reason="stop",
            )

        monkeypatch.setattr(llm, "complete", complete)
        if stage == "single":
            return await engine._single_pass_synthesis(chunks, files, context, budgets)
        cluster = {
            "summary": "x is set [1].",
            "file_paths": list(files),
            "file_reference_map": {"cited.py": 1, "unused.py": 2},
        }
        return await engine._reduce_synthesis(
            [cluster], chunks, files, context, budgets
        )

    sources = (await report("[1]")).partition("## Sources")[2]
    assert "[1] cited.py" in sources
    assert "unused.py" not in sources

    report_format = systems[0].partition("<format>")[2]
    assert "at most 700 words" in report_format
    before_first_heading, _, _ = report_format.partition("## ")
    assert "Direct answer to the question" in before_first_heading
    key_facts, _, not_found = report_format.partition("## Key Facts")[2].partition(
        "## Not Found"
    )
    assert "`path:start-end [N]`" in key_facts
    assert "the sources do not answer" in not_found

    # An answer without citations still shows what was read.
    uncited = (await report("")).partition("## Sources")[2]
    assert "cited.py" in uncited and "unused.py" in uncited
