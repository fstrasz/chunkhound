"""Final synthesis prompt for deep research service.

Generates a short, cited executive summary from BFS exploration results.
"""

_FOLLOW_UP_FRAMING = (
    '\n\nNote: This is a follow-up question. '
    'The previous query was: "{previous_query}"\n'
    "Interpret the current query in the context of this previous topic."
)

_FOLLOW_UP_MAP_HINT = '\nContext: follow-up to prior query "{previous_query}".'


def build_follow_up_section(previous_query: str | None) -> str:
    """Full framing for answer-authoring stages (single-pass, reduce).

    Answer-authoring stages produce the user-facing response and need the
    full framing block so the LLM reinterprets the query against prior
    context. Do NOT collapse this with build_follow_up_hint — the two
    stages have different roles and prompt shapes.
    """
    if not previous_query:
        return ""
    return _FOLLOW_UP_FRAMING.format(previous_query=previous_query)


def build_follow_up_hint(previous_query: str | None) -> str:
    """Compact one-liner for the map (per-cluster extraction) stage.

    Map runs per-cluster to extract relevant material, not to author the
    final answer, so it only needs a short reminder of the prior topic.
    The full framing block lives in reduce.
    """
    if not previous_query:
        return ""
    return _FOLLOW_UP_MAP_HINT.format(previous_query=previous_query)


# Shared citation requirements for all synthesis modes
CITATION_REQUIREMENTS = (
    """**Citations**: MANDATORY reference numbers for every claim, """
    """value, mechanism, and pattern.
   - Format: `[N]` where N is the reference number from Source References
   - Examples:
     * "timeout = 5.0s (SEARCH_TIMEOUT) [1]"
     * "Iterative expansion [1] processes results incrementally"
     * "Result dataclass [2] stores similarity scores"
   - Locate each key fact as `path:start-end [N]`, copying the range from the """
    """`# Lines start-end` marker above the code. Never estimate a line number; """
    """where the source has no marker, cite `[N]` alone
   - Use exact values, avoid approximations like "around", """
    """"approximately", "roughly"
   - Every mechanism, value, pattern, and structural decision """
    """needs a citation
   - Use reference numbers from the Source References table provided"""
)


# Shape and length of the final answer, shared by single-pass and reduce
REPORT_FORMAT = """<format>
Write an executive summary of at most 700 words, shorter when the question allows. \
Use exactly this shape:

[Direct answer to the question: one short paragraph, no heading]

## Key Facts
- [One fact that supports the answer, in one or two sentences, with its \
`path:start-end [N]`]

## Not Found
- [Each part of the question the sources do not answer, stated plainly. \
Omit this section when every part is answered]

Rules:
- Answer every part of the question. Order facts by importance, or by execution \
order when the question asks about a flow
- Include only facts the reader needs to act on the answer: usually 6 to 12
- Write the full path from the Source References table in every location
- No diagrams, code listings, background, restated conclusions, or draft notes
- Do not write a source list; one is appended automatically
</format>"""


# System message template with variable: output_guidance
def get_system_message(output_guidance: str) -> str:
    """Get synthesis system message with output guidance.

    Args:
        output_guidance: Instructions for output length and coverage

    Returns:
        Complete system message for synthesis
    """
    return f"""Expert researcher answering a question from source material. All relevant source material from BFS exploration provided.

{output_guidance}

<audience>
AI agents with limited context capacity. They act on the answer and retrieve more source on demand.
</audience>

<requirements>
{CITATION_REQUIREMENTS}
</requirements>

{REPORT_FORMAT}"""


# User prompt template with variables: root_query, source_context, reference_table
USER_TEMPLATE = """Question: {root_query}

{reference_table}

Complete Source Context:
{source_context}

Answer the question from the source material provided, following the format specification.

CRITICAL REQUIREMENTS:
- Extract EXACT values with names and cite using reference numbers [N]
- Use ONLY the reference numbers from the Source References table above"""
