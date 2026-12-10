"""Deterministic references into the Knowledge Graph.

Explicit step phrases and node IDs are resolved from the question text
and the nodes that were actually loaded. Nothing in here is selected by
embedding similarity, and missing numbers are not invented.
"""

import re
from typing import Any, Optional


# Note: the step number is always the trailing number of the step ID,
# e.g. S003 -> 3 (see step_number_of_node).

# Stored node type from Knowledge_graph/schema.py (Arbeitsschritt).
STEP_NODE_TYPE = "Arbeitsschritt"

_CARDINAL_WORDS = {
    # "ein"/"eine" fehlen absichtlich: sonst wird z.B.
    # "In welchem Schritt eine Mutter?" als Schritt 1 gelesen.
    "eins": 1,
    "zwei": 2,
    "drei": 3,
    "vier": 4,
    "fünf": 5,
    "fuenf": 5,
    "sechs": 6,
    "sieben": 7,
    "acht": 8,
    "neun": 9,
    "zehn": 10,
    "elf": 11,
    "zwölf": 12,
    "zwoelf": 12,
}

_ORDINAL_WORDS = {
    "erster": 1,
    "erste": 1,
    "ersten": 1,
    "erstem": 1,
    "erstes": 1,
    "zweiter": 2,
    "zweite": 2,
    "zweiten": 2,
    "zweitem": 2,
    "zweites": 2,
    "dritter": 3,
    "dritte": 3,
    "dritten": 3,
    "drittem": 3,
    "drittes": 3,
    "vierter": 4,
    "vierte": 4,
    "vierten": 4,
    "viertem": 4,
    "viertes": 4,
    "fünfter": 5,
    "fünfte": 5,
    "fünften": 5,
    "fünftem": 5,
    "fünftes": 5,
    "fuenfter": 5,
    "fuenfte": 5,
    "fuenften": 5,
    "sechster": 6,
    "sechste": 6,
    "sechsten": 6,
    "sechstem": 6,
    "siebter": 7,
    "siebte": 7,
    "siebten": 7,
    "achter": 8,
    "achte": 8,
    "achten": 8,
    "neunter": 9,
    "neunte": 9,
    "neunten": 9,
    "zehnter": 10,
    "zehnte": 10,
    "zehnten": 10,
    "elfter": 11,
    "elfte": 11,
    "elften": 11,
    "zwölfter": 12,
    "zwölfte": 12,
    "zwölften": 12,
    "zwoelfter": 12,
    "zwoelfte": 12,
    "zwoelften": 12,
}

_NUMBER_TOKEN = r"(\d+|[^\W\d_]+)"

# "Schritt Nummer 2", "Schritt Nr. 2", "Schritt 2", "Schritte 2"
_STEP_NUMBER_PATTERN = re.compile(
    rf"(?<!\w)schritte?n?[\s-]+(?:(?:nummer|nr)\.?\s*)?{_NUMBER_TOKEN}",
    re.IGNORECASE,
)

# "den zweiten Schritt"
_ORDINAL_STEP_PATTERN = re.compile(
    r"(?<!\w)([^\W\d_]+)\s+schritte?n?(?!\w)",
    re.IGNORECASE,
)

# "Nummer 2" / "Nr. 2" after the question has already mentioned a step.
_BARE_NUMMER_PATTERN = re.compile(
    rf"(?<!\w)(?:nummer|nr)\.?\s*{_NUMBER_TOKEN}",
    re.IGNORECASE,
)

_STEP_WORD_PATTERN = re.compile(
    r"(?<!\w)schritte?n?(?!\w)",
    re.IGNORECASE,
)

_TRAILING_NUMBER = re.compile(r"(\d+)$")


def question_mentions(value: str, question: str) -> bool:
    """True when value occurs as its own token, case-insensitively."""

    return _mention_position(value, question) is not None


def _mention_position(value: str, question: str) -> Optional[int]:
    """Position of value as a whole word in question, or None."""

    value = value.strip()

    if not value or not question:
        return None

    match = re.search(
        rf"(?<!\w){re.escape(value)}(?!\w)",
        question,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    return match.start()


def _parse_cardinal(token: str) -> Optional[int]:
    """'3' or 'drei' -> 3. Unknown words -> None."""

    token = token.lower()

    if token.isdigit():
        number = int(token)

        if number < 1:
            return None

        return number

    return _CARDINAL_WORDS.get(token)


def _parse_ordinal(token: str) -> Optional[int]:
    """'dritten' -> 3. Unknown words -> None."""

    return _ORDINAL_WORDS.get(token.lower())


def _iter_step_number_hits(question: str) -> list[tuple[int, int]]:
    """Return (character position, step number) for explicit step phrases."""

    if not question or _STEP_WORD_PATTERN.search(question) is None:
        return []

    hits = []

    for match in _STEP_NUMBER_PATTERN.finditer(question):
        number = _parse_cardinal(match.group(1))

        if number is not None:
            hits.append((match.start(), number))

    for match in _ORDINAL_STEP_PATTERN.finditer(question):
        number = _parse_ordinal(match.group(1))

        if number is not None:
            hits.append((match.start(), number))

    for match in _BARE_NUMMER_PATTERN.finditer(question):
        number = _parse_cardinal(match.group(1))

        if number is not None:
            hits.append((match.start(), number))

    hits.sort()

    return hits


def extract_step_numbers(question: str) -> list[int]:
    """Step numbers in the order they are mentioned. Duplicates are dropped."""

    numbers = []
    seen = set()

    for _, number in _iter_step_number_hits(question):
        if number in seen:
            continue

        seen.add(number)
        numbers.append(number)

    return numbers


def step_number_of_node(node: dict[str, Any]) -> Optional[int]:
    """
    Numeric suffix of an Arbeitsschritt id.

    Trailing digits are the step number. Other node types are ignored,
    so a tool id with the same digits is not treated as a step.
    """

    if node.get("type") != STEP_NODE_TYPE:
        return None

    node_id = node.get("id")

    if not isinstance(node_id, str):
        return None

    match = _TRAILING_NUMBER.search(node_id.strip())

    if match is None:
        return None

    number = int(match.group(1))

    if number < 1:
        return None

    return number


def resolve_structured_nodes(
    question: str,
    nodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Exact graph nodes for IDs and numbered steps written in the question.

    The result only contains nodes from ``nodes``. A requested step number
    with no Arbeitsschritt in the graph is omitted.
    """

    by_id: dict[str, dict[str, Any]] = {}

    for node in nodes:
        node_id = node.get("id")

        if isinstance(node_id, str) and node_id and node_id not in by_id:
            by_id[node_id] = node

    steps_by_number: dict[int, list[dict[str, Any]]] = {}

    for node in nodes:
        number = step_number_of_node(node)

        if number is None:
            continue

        steps_by_number.setdefault(number, []).append(node)

    placed: list[tuple[int, str, str]] = []

    for node_id in by_id:
        position = _mention_position(node_id, question)

        if position is not None:
            placed.append((position, node_id, "id"))

    seen_numbers = set()

    for position, number in _iter_step_number_hits(question):
        if number in seen_numbers:
            continue

        seen_numbers.add(number)

        for node in steps_by_number.get(number, []):
            placed.append((position, node["id"], "structured"))

    placed.sort(key=lambda item: item[0])

    selected = []
    seen_ids = set()

    for _, node_id, match_type in placed:
        if node_id in seen_ids:
            continue

        seen_ids.add(node_id)
        selected.append({
            **by_id[node_id],
            "match_type": match_type,
        })

    return selected


def combine_retrieval_seeds(
    structured_nodes: list[dict[str, Any]],
    ranked_nodes: list[dict[str, Any]],
    similarity_threshold: float,
    seed_top_k: int,
) -> list[dict[str, Any]]:
    """
    Exact matches first, then the usual semantic seeds.

    Structured nodes are not filtered by similarity and are not cut off by
    seed_top_k. Semantic nodes keep the existing threshold and top-k limit.
    """

    seeds = []
    seen = set()

    for node in structured_nodes:
        node_id = node.get("id")

        if not node_id or node_id in seen:
            continue

        seen.add(node_id)
        seeds.append({
            **node,
            "score": 1.0,
            "match_type": node.get("match_type") or "structured",
        })

    semantic_added = 0

    for node in ranked_nodes:
        node_id = node.get("id")

        if not node_id or node_id in seen:
            continue

        if float(node.get("score", 0.0)) < similarity_threshold:
            continue

        seeds.append(node)
        seen.add(node_id)
        semantic_added += 1

        if semantic_added >= seed_top_k:
            break

    return seeds
