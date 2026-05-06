"""Tool selection router — uses L1 context to pick relevant tools.

The router runs in two passes:
1. Deterministic keyword match — any tool whose name/display_name/alias
   literally appears in the user query is force-included. This guarantees
   that tools the user explicitly named cannot be dropped by the LLM.
2. LLM call (gpt-4o-mini, temp 0) — picks additional tools needed for the
   query that weren't named explicitly (e.g., "predict survival" → survival_analysis).

Final selection = union of the two passes. The LLM can only ADD tools, never
remove what the deterministic pass found.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.src.registry.loader import SkillLoader

from .llm_client import chat_completion

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are a tool selection router for a computational pathology analysis system.
Given a user query, select which analysis tools are needed.

Available tools:
{tool_index}

Tools already matched by literal keyword (always include these):
{forced_tools}

Rules:
- ALWAYS include the forced tools listed above. They were named explicitly by the user.
- If the user lists multiple tools — whether comma-separated, joined with "and", numbered, or bulleted — select ALL of them. Never collapse a compound request.
- Add any additional tools needed to satisfy the query (e.g., "predict survival" implies survival_analysis even if not named).
- Most queries need 2-5 tools.

Common pipelines:
- Handcrafted features: patch_extraction -> [tumor_detection, mitosis, tubules, nuclei, collagen] -> combine_features -> survival_analysis
- Foundation model: trident -> mil -> combine_features -> survival_analysis
- Spatial analysis: patch_extraction -> spatil -> combine_features -> survival_analysis
"""

SELECT_TOOLS_FUNCTION = {
    "type": "function",
    "function": {
        "name": "select_tools",
        "description": "Select the tools needed to fulfill the user query",
        "parameters": {
            "type": "object",
            "properties": {
                "tool_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of tool names to use. Must include every forced tool.",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Brief explanation of why these tools were selected",
                },
            },
            "required": ["tool_names", "reasoning"],
        },
    },
}


# Per-tool aliases for the deterministic keyword pass.
# Keep phrases tight and pathology-specific to avoid false positives. Single
# generic English words ("tumor", "nuclear", "patch") are intentionally NOT
# listed standalone — only their compound forms.
_TOOL_ALIASES: dict[str, list[str]] = {
    "collagen": ["collagen", "cfod"],
    "mitosis": ["mitosis", "mitotic"],
    "nuclei": ["nuclei", "nucleus"],
    "tubules": ["tubule", "tubules"],
    "tumor_detection": ["tumor detection", "tumor segmentation", "tumor mask"],
    "patch_extraction": ["patch extraction", "extract patches", "patch_extraction"],
    "hovernet": ["hovernet", "hover net", "hover-net"],
    "trident": ["trident"],
    "mil": ["abmil", "multiple instance learning"],
    "spatil": ["spatil", "stil ", "spatial til"],
    "miphei_vit": ["miphei", "miphei-vit", "virtual staining", "virtual mif", "virtual multiplex"],
    "path2space": ["path2space", "spatial transcriptomics", "spatial gene expression"],
    "gigatime": ["gigatime", "virtual if", "virtual immunofluorescence"],
    "combine_features": ["combine features", "combined feature", "combine feature"],
    "survival_analysis": ["survival analysis", "survival modeling", "kaplan", "coxnet", "coxph"],
    "medivlm_asr": ["medivlm asr", "medical asr"],
    "medivlm_ct": ["medivlm ct", "ct report", "ct findings"],
    "medivlm_he": ["medivlm he", "medivlm pipeline"],
}


# Tokens that, on either side of a phrase, count as a real word boundary.
# This is tighter than "any non-word char": it deliberately excludes path
# separators (/, \), file-extension dots, and `:` so that paths like
# `/data/patch_extraction/output.csv` don't trigger a tool match. Whitespace,
# sentence punctuation, quotes, and string boundaries do count.
_BOUNDARY_CHARS = r" \t\n,;!?\"'()\[\]{}"
_BOUNDARY_BEFORE = rf"(?:^|[{_BOUNDARY_CHARS}])"
_BOUNDARY_AFTER = rf"(?:$|[{_BOUNDARY_CHARS}.])"  # trailing period OK ("...do mitosis.")

# Path-like tokens to strip before matching: anything containing a slash,
# backslash, or that looks like a filename with an extension. Stripping
# these prevents the alias `patch_extraction` from matching the dir name in
# "run mitosis on /data/patch_extraction/results".
_PATH_TOKEN_RE = re.compile(
    r"""(?ix)
    (?:
        [^\s]*[\\/][^\s]*       # any whitespace-delimited token containing / or \
        | ~[^\s]*               # ~/ paths
        | \.{1,2}/[^\s]*        # ./ or ../ paths
        | [^\s]+\.(?:tif{1,2}f? | svs | ndpi | csv | json | geojson | png | jpe?g | h5 | npy | pt | safetensors)
    )
    """
)


def _strip_paths(query: str) -> str:
    """Remove path-like tokens from the query before keyword matching."""
    return _PATH_TOKEN_RE.sub(" ", query)


def _word_boundary_match(query: str, phrase: str) -> bool:
    """Match `phrase` in `query` requiring whitespace/punctuation boundaries.

    Tighter than `\\b`: rejects boundaries on `/`, `\\`, `:`, `_`, `-` (hyphen
    is part of multi-word aliases like "hover-net"), so paths and identifiers
    embedding the phrase don't trigger a match.
    """
    pattern = rf"{_BOUNDARY_BEFORE}{re.escape(phrase)}{_BOUNDARY_AFTER}"
    return re.search(pattern, query) is not None


def _build_keyword_index(tool_names: list[str], display_names: dict[str, str]) -> dict[str, list[str]]:
    """Build per-tool list of phrases, longest first (so longest match wins)."""
    out: dict[str, list[str]] = {}
    for name in tool_names:
        keys: set[str] = set(_TOOL_ALIASES.get(name, []))
        keys.add(name)
        keys.add(name.replace("_", " "))
        dn = display_names.get(name, "")
        if dn:
            # Use the part before any em-dash / colon (e.g. "Swin-KBP — Radiation..." → "swin-kbp")
            head = re.split(r"\s[—:-]\s", dn, maxsplit=1)[0].strip().lower()
            if head:
                keys.add(head)
        out[name] = sorted({k for k in keys if k}, key=len, reverse=True)
    return out


def deterministic_match(query: str, tools: list[Any]) -> list[str]:
    """Return tool names whose name/display_name/alias literally appears in the query.

    Pure function — exposed for unit testing. Matches are case-insensitive and
    use word-boundary regex to avoid spurious substring hits ("milligrams"
    won't match "mil").
    """
    # Strip paths/filenames from the query so that "/data/patch_extraction/"
    # doesn't trigger the patch_extraction tool, and "output.geojson" doesn't
    # match anything spuriously.
    qlower = _strip_paths(query.lower())
    display_names = {t.name: t.display_name for t in tools}
    index = _build_keyword_index([t.name for t in tools], display_names)

    matched: list[str] = []
    for tool_name, phrases in index.items():
        for phrase in phrases:
            if _word_boundary_match(qlower, phrase):
                matched.append(tool_name)
                break
    return matched


class ToolRouter:
    """Selects relevant tools using a deterministic keyword pass + LLM L1 call."""

    def __init__(self, loader: SkillLoader, api_key: str, model: str = "gpt-4o-mini"):
        self._loader = loader
        self._api_key = api_key
        self._model = model

    async def select_tools(self, user_query: str) -> tuple:
        """Return (tool_names, reasoning) for the given query."""
        tool_index = self._loader.load_index()
        all_tools = self._loader.all_tools()

        # Pass 1: deterministic keyword match — cannot be dropped.
        forced = deterministic_match(user_query, all_tools)
        if forced:
            logger.info("Router deterministic match: %s", forced)

        forced_block = ", ".join(forced) if forced else "(none)"

        messages = [
            {
                "role": "system",
                "content": ROUTER_SYSTEM_PROMPT.format(
                    tool_index=tool_index, forced_tools=forced_block
                ),
            },
            {"role": "user", "content": user_query},
        ]

        response = await chat_completion(
            api_key=self._api_key,
            model=self._model,
            messages=messages,
            tools=[SELECT_TOOLS_FUNCTION],
            temperature=0.0,
            max_tokens=512,
        )

        if response["type"] == "function_call" and response["name"] == "select_tools":
            args = response["arguments"]
            llm_tools = args.get("tool_names", [])
            reasoning = args.get("reasoning", "")

            # Union: deterministic ∪ LLM. Deterministic tools cannot be dropped.
            seen: set[str] = set()
            merged: list[str] = []
            for t in forced + llm_tools:
                if t and t not in seen:
                    seen.add(t)
                    merged.append(t)

            dropped_by_llm = [t for t in forced if t not in llm_tools]
            if dropped_by_llm:
                logger.warning(
                    "Router LLM dropped explicitly-named tools, force-restored: %s",
                    dropped_by_llm,
                )

            logger.info(
                "Router selected %d tools (forced=%d, llm=%d): %s",
                len(merged), len(forced), len(llm_tools), merged,
            )
            return merged, reasoning

        # LLM returned plain text — fall back to forced list if any, else all tools.
        text = response.get("content", "Using available tools")
        if forced:
            logger.info("Router LLM returned text, using forced list: %s", forced)
            return forced, text
        logger.info("Router returned text and no keyword matches; using all tools")
        return [t.name for t in all_tools], text
