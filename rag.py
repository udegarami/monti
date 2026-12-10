import os
import threading
import time
from typing import Any, Optional

import numpy as np
import yaml

from step_references import (
    combine_retrieval_seeds,
    extract_step_numbers,
    question_mentions,
    resolve_structured_nodes,
    step_number_of_node,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# Configuration
# ============================================================

with open(
    os.path.join(BASE_DIR, "config.yaml"),
    encoding="utf-8",
) as file:
    CONFIG = yaml.safe_load(file)


# ============================================================
# Embedding model
# ============================================================

embedding_model = None


def load_model():
    """Lädt das Embedding-Modell einmal pro Server-Prozess."""

    global embedding_model

    if embedding_model is not None:
        return

    from sentence_transformers import SentenceTransformer

    print("Embedding-Modell wird geladen...")

    embedding_model = SentenceTransformer(
        CONFIG["rag"]["embedding_model"]
    )

    print("Embedding-Modell ist bereit.")


# ============================================================
# ArangoDB Knowledge Graph
# ============================================================

graph_config = CONFIG["knowledge_graph"]

_arango_db = None


def get_arango_db():
    """Opens the configured Knowledge Graph database on first use."""

    global _arango_db

    if _arango_db is not None:
        return _arango_db

    from arango import ArangoClient

    client = ArangoClient(
        hosts=graph_config["url"]
    )

    _arango_db = client.db(
        graph_config["database"],
        username=graph_config["username"],
        password=graph_config["password"],
    )

    return _arango_db


# ============================================================
# In-memory embedding index
# ============================================================
#
# The existing graph has no persisted vectors or ArangoDB vector
# index yet. This index deliberately keeps the current Monti
# approach: embed the available knowledge locally, then retrieve
# graph facts from ArangoDB.
# ============================================================

graph_index_lock = threading.Lock()
graph_index: dict[str, Any] = {
    "loaded_at": 0.0,
    "nodes": [],
    "embeddings": None,
}


def invalidate_graph_cache() -> None:
    """Drop cached node embeddings after a graph write/import."""

    with graph_index_lock:
        graph_index["loaded_at"] = 0.0
        graph_index["nodes"] = []
        graph_index["embeddings"] = None

    print("Knowledge-Graph-Cache wurde geleert.")


def _node_search_text(node: dict[str, Any]) -> str:
    """Creates the text that represents one vertex for semantic search."""

    parts = [
        f"Typ: {node['type']}",
        f"ID: {node['id']}",
        f"Name: {node['name']}",
    ]

    # These fields are not present in every current export. Including
    # them here makes retrieval automatically richer after a future
    # provenance-aware graph import.
    for field, label in (
        ("description", "Beschreibung"),
        ("source_text", "Quelltext"),
    ):
        value = node.get(field)

        if isinstance(value, str) and value.strip():
            parts.append(f"{label}: {value.strip()}")

    return "\n".join(parts)


def _normalise_node(
    document: dict[str, Any],
    collection_name: str,
) -> Optional[dict[str, Any]]:
    """Normalises vertices from all type-specific collections."""

    node_id = document.get("id") or document.get("_key")
    node_type = document.get("type")
    node_name = document.get("name")

    if not all(
        isinstance(value, str) and value.strip()
        for value in (node_id, node_type, node_name)
    ):
        print(
            "WARNUNG: Unvollständiger Graph-Node wird bei der "
            f"Suche übersprungen: {collection_name}/{document.get('_key', '?')}"
        )
        return None

    arango_id = document.get("_id")

    if not arango_id:
        document_key = document.get("_key") or node_id
        arango_id = f"{collection_name}/{document_key}"

    node = {
        "id": node_id,
        "type": node_type,
        "name": node_name,
        "arango_id": arango_id,
    }

    for field in (
        "description",
        "source_text",
        "source_document",
        "source_page",
    ):
        if field in document:
            node[field] = document[field]

    node["search_text"] = _node_search_text(node)

    return node


def load_graph_nodes() -> list[dict[str, Any]]:
    """Loads all vertices that are eligible as semantic search seeds."""

    print("Knowledge-Graph-Nodes werden aus ArangoDB geladen...")

    database = get_arango_db()
    nodes = []

    for collection_name in graph_config["vertex_collections"]:
        collection = database.collection(collection_name)

        for document in collection.all():
            node = _normalise_node(document, collection_name)

            if node is not None:
                nodes.append(node)

    print(f"{len(nodes)} Knowledge-Graph-Nodes geladen.")

    return nodes


def _get_graph_index() -> tuple[list[dict[str, Any]], Optional[np.ndarray]]:
    """Returns a short-lived cache so the graph is not embedded per request."""

    load_model()

    cache_ttl = float(
        graph_config.get("cache_ttl_seconds", 30)
    )
    now = time.monotonic()

    with graph_index_lock:
        cache_is_current = (
            graph_index["embeddings"] is not None
            and now - graph_index["loaded_at"] < cache_ttl
        )

        if cache_is_current:
            return graph_index["nodes"], graph_index["embeddings"]

        nodes = load_graph_nodes()

        if nodes:
            embeddings = embedding_model.encode(
                [node["search_text"] for node in nodes],
                normalize_embeddings=True,
            )
        else:
            embeddings = None

        graph_index["loaded_at"] = now
        graph_index["nodes"] = nodes
        graph_index["embeddings"] = embeddings

        return nodes, embeddings


# ============================================================
# Semantic seed-node retrieval
# ============================================================

def _question_mentions(value: str, question: str) -> bool:
    """Matches a node ID or full node name without partial-word matches."""

    return question_mentions(value, question)


def _rank_seed_nodes(
    question: str,
    nodes: list[dict[str, Any]],
    node_embeddings: np.ndarray,
) -> list[dict[str, Any]]:
    """Ranks nodes by semantic similarity and explicit entity matches."""

    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True,
    )

    similarities = np.dot(
        node_embeddings,
        question_embedding,
    )

    ranked_nodes = []

    for index, node in enumerate(nodes):
        score = float(similarities[index])
        match_type = "semantic"

        # IDs such as S001 or W004 should always be useful retrieval
        # anchors when they are explicitly named by an employee.
        if _question_mentions(node["id"], question):
            score = 1.0
            match_type = "id"

        elif _question_mentions(node["name"], question):
            score = min(1.0, score + 0.15)
            match_type = "name+semantic"

        ranked_nodes.append({
            **node,
            "score": score,
            "match_type": match_type,
        })

    ranked_nodes.sort(
        key=lambda node: node["score"],
        reverse=True,
    )

    return ranked_nodes


# ============================================================
# Graph traversal and context construction
# ============================================================

TRAVERSAL_QUERY = """
FOR vertex, edge, path IN 1..@max_depth ANY @start_vertex @@edge_collection
    OPTIONS {
        bfs: true,
        uniqueVertices: "path",
        uniqueEdges: "path"
    }
    LIMIT @max_paths
    RETURN path
"""


def traversal_bind_vars(seed: dict[str, Any]) -> dict[str, Any]:
    """Bind variables for one exact or semantic seed vertex."""

    return {
        "start_vertex": seed["arango_id"],
        "@edge_collection": graph_config["edge_collection"],
        "max_depth": int(graph_config["traversal_depth"]),
        "max_paths": int(graph_config["max_paths_per_seed"]),
    }


def _display_node(node: dict[str, Any]) -> str:
    """Readable label for the LLM / user — without technical IDs."""

    node_id = node.get("id") or node.get("_key") or "?"
    node_type = node.get("type") or "Unbekannter Typ"
    node_name = node.get("name") or node_id

    # Keine IDs wie S005 / W002 in der Antwort — nur Typ und Name
    label = f"[{node_type}] {node_name}"
    step_number = step_number_of_node(node)

    if step_number is not None:
        label = f"{label} (Schritt {step_number})"

    description = node.get("description")

    if isinstance(description, str) and description.strip():
        label = f"{label} — {description.strip()}"

    return label


def _traverse_from_seed(seed: dict[str, Any]) -> list[dict[str, Any]]:
    """Retrieves bounded, connected paths for one seed node."""

    try:
        cursor = get_arango_db().aql.execute(
            TRAVERSAL_QUERY,
            bind_vars=traversal_bind_vars(seed),
        )

        return list(cursor)

    except Exception as error:
        print(
            "WARNUNG: Graph-Traversierung fehlgeschlagen für "
            f"{seed['arango_id']}: {error}"
        )
        return []


def _facts_from_path(path: dict[str, Any]) -> list[str]:
    """Turns an ArangoDB traversal path into readable, grounded facts."""

    vertices = path.get("vertices", [])
    edges = path.get("edges", [])

    if len(vertices) != len(edges) + 1:
        return []

    facts = []

    for index, edge in enumerate(edges):
        relation_type = edge.get("type", "VERBUNDEN_MIT")
        first_vertex = vertices[index]
        second_vertex = vertices[index + 1]

        # Traversal is intentionally ANY so questions can start at a
        # part or tool as well as at a step. Preserve the stored edge
        # direction in the fact even when ArangoDB traversed it inbound.
        if edge.get("_from") == first_vertex.get("_id"):
            source_node = first_vertex
            target_node = second_vertex
        elif edge.get("_from") == second_vertex.get("_id"):
            source_node = second_vertex
            target_node = first_vertex
        else:
            source_node = first_vertex
            target_node = second_vertex

        source = _display_node(source_node)
        target = _display_node(target_node)

        facts.append(
            f"{source} —{relation_type}→ {target}"
        )

    return facts


def _build_graph_context(
    seeds: list[dict[str, Any]],
) -> tuple[str, dict[str, list[str]]]:
    """Builds the compact fact context that is passed to Ollama."""

    if not seeds:
        return "", {}

    seed_lines = [
        _display_node(seed)
        for seed in seeds
    ]

    unique_facts = []
    facts_by_seed = {}
    seen_facts = set()
    max_facts = int(graph_config["max_context_facts"])

    for seed in seeds:
        seed_facts = []

        for path in _traverse_from_seed(seed):
            for fact in _facts_from_path(path):
                if fact in seen_facts:
                    continue

                seen_facts.add(fact)
                seed_facts.append(fact)
                unique_facts.append(fact)

                if len(unique_facts) >= max_facts:
                    break

            if len(unique_facts) >= max_facts:
                break

        facts_by_seed[seed["id"]] = seed_facts

        if len(unique_facts) >= max_facts:
            break

    context_sections = [
        "Knowledge-Graph-Kontext:",
        "Relevante Knoten:",
        *[f"- {line}" for line in seed_lines],
    ]

    if unique_facts:
        context_sections.extend([
            "",
            "Verknüpfte, dokumentierte Fakten:",
            *[f"- {fact}" for fact in unique_facts],
        ])
    else:
        context_sections.extend([
            "",
            "Für die relevanten Knoten wurden keine "
            "weiteren Graph-Verknüpfungen gefunden.",
        ])

    return "\n".join(context_sections), facts_by_seed


# ============================================================
# Public RAG interface
# ============================================================

def search_knowledge(question: str):
    """
    Hybrid retrieval.

    Explicit step phrases and node IDs are loaded directly from the
    graph. Semantic embedding search still supplies the other seeds.
    The return shape remains compatible with server.py and llm.py.
    """

    nodes, node_embeddings = _get_graph_index()

    if not nodes or node_embeddings is None:
        print("Kein Knowledge-Graph-Wissen in ArangoDB gefunden.")
        return "", []

    structured_nodes = resolve_structured_nodes(question, nodes)
    requested_numbers = extract_step_numbers(question)
    found_numbers = {
        step_number_of_node(node)
        for node in structured_nodes
    }
    missing_numbers = [
        number
        for number in requested_numbers
        if number not in found_numbers
    ]

    if structured_nodes:
        print(
            "Strukturierte Treffer: "
            + ", ".join(node["id"] for node in structured_nodes)
        )

    if missing_numbers:
        print(
            "Keine exakten Schritt-Nodes für: "
            + ", ".join(str(number) for number in missing_numbers)
        )

    ranked_nodes = _rank_seed_nodes(
        question,
        nodes,
        node_embeddings,
    )

    similarity_threshold = float(
        CONFIG["rag"]["similarity_threshold"]
    )
    seed_top_k = int(
        CONFIG["rag"]["seed_top_k"]
    )

    seeds = combine_retrieval_seeds(
        structured_nodes,
        ranked_nodes,
        similarity_threshold,
        seed_top_k,
    )

    if not seeds:
        print("Keine ausreichend passenden Graph-Nodes gefunden.")
        return "", []

    relevant_knowledge, facts_by_seed = _build_graph_context(seeds)

    search_results = [
        {
            # Existing frontend code can continue using text + score.
            "text": _display_node(seed),
            "score": round(seed["score"], 3),
            "node_id": seed["id"],
            "node_type": seed["type"],
            "name": seed["name"],
            "match_type": seed["match_type"],
            "graph_facts": facts_by_seed.get(seed["id"], []),
        }
        for seed in seeds
    ]

    return relevant_knowledge, search_results


# ============================================================
# Graph-based helpers for tools and steps
# (alongside semantic search; does not replace embeddings)
# ============================================================

# Collections and relation types from build_graph / graph_writer
TOOL_COLLECTION = "kg_tools"
STEP_COLLECTION = "kg_steps"
REQUIRES_TOOL_RELATION = "REQUIRES_TOOL"
NEXT_RELATION = "NEXT"


def list_known_tool_names():
    """
    Liest alle Werkzeug-Namen aus kg_tools.
    Wird genutzt, um VLM-Text sicher gegen echte Graph-Namen zu pruefen.
    """

    try:
        database = get_arango_db()
        collection = database.collection(TOOL_COLLECTION)
        names = []

        for document in collection.all():
            name = document.get("name")

            if isinstance(name, str) and name.strip():
                names.append(name.strip())

        return names

    except Exception as error:
        print(f"WARNUNG: Werkzeug-Namen konnten nicht geladen werden: {error}")
        return []


def find_tool_by_name(tool_name):
    """
    Findet einen Werkzeug-Knoten in kg_tools anhand des Namens.
    Vergleich ohne Gross-/Kleinschreibung.
    """

    if not tool_name or not str(tool_name).strip():
        return None

    wanted = tool_name.strip().lower()

    try:
        database = get_arango_db()
        collection = database.collection(TOOL_COLLECTION)

        for document in collection.all():
            name = document.get("name")

            if not isinstance(name, str):
                continue

            if name.strip().lower() == wanted:
                tool_id = document.get("id") or document.get("_key")

                return {
                    "id": tool_id,
                    "type": document.get("type", "Werkzeug"),
                    "name": name.strip(),
                    "description": document.get("description", ""),
                    "arango_id": document.get("_id")
                    or f"{TOOL_COLLECTION}/{document.get('_key') or tool_id}",
                }

    except Exception as error:
        print(f"WARNUNG: Werkzeug-Suche fehlgeschlagen: {error}")

    return None


def find_steps_for_tool(tool_name):
    """
    Findet Arbeitsschritte, die ein Werkzeug ueber REQUIRES_TOOL nutzen.

    In Monti zeigt die Kante vom Schritt zum Werkzeug:
      kg_steps/S00x  --REQUIRES_TOOL-->  kg_tools/W00x

    Gibt eine Liste von Dicts zurueck (id, name, step_number)
    oder eine leere Liste, wenn nichts gefunden wurde.
    """

    tool = find_tool_by_name(tool_name)

    if tool is None:
        print(f"Kein Werkzeug mit Name '{tool_name}' im Graph gefunden.")
        return []

    tool_arango_id = tool["arango_id"]
    edge_name = graph_config["edge_collection"]

    try:
        database = get_arango_db()
        edge_collection = database.collection(edge_name)
        step_collection = database.collection(STEP_COLLECTION)
        steps = []
        seen_ids = set()

        # Gleiche Richtung wie in graph_writer.find_steps_using_node:
        # _to = Werkzeug, _from = Arbeitsschritt
        for edge in edge_collection.all():
            if edge.get("type") != REQUIRES_TOOL_RELATION:
                continue

            if edge.get("_to") != tool_arango_id:
                continue

            source = edge.get("_from", "")
            parts = source.split("/", 1)

            if len(parts) != 2:
                continue

            source_collection, step_key = parts

            if source_collection != STEP_COLLECTION:
                continue

            if not step_collection.has(step_key):
                continue

            document = step_collection.get(step_key)
            step_id = document.get("id", step_key)

            if step_id in seen_ids:
                continue

            seen_ids.add(step_id)

            step_number = step_number_of_node({
                "id": step_id,
                "type": document.get("type", "Arbeitsschritt"),
            })

            steps.append({
                "id": step_id,
                "name": document.get("name", step_id),
                "description": document.get("description", ""),
                "step_number": step_number,
                "type": document.get("type", "Arbeitsschritt"),
            })

        steps.sort(key=lambda item: (
            item["step_number"] is None,
            item["step_number"] if item["step_number"] is not None else 0,
            item["id"],
        ))

        return steps

    except Exception as error:
        print(f"WARNUNG: Schritt-Suche fuer Werkzeug fehlgeschlagen: {error}")
        return []


def find_next_step(step_id):
    """
    Folgeschritt ueber die NEXT-Kante:
      kg_steps/S00x  --NEXT-->  kg_steps/S00y

    Gibt ein Dict zurueck oder None.
    """

    if not step_id:
        return None

    edge_name = graph_config["edge_collection"]
    from_id = f"{STEP_COLLECTION}/{step_id}"

    try:
        database = get_arango_db()
        edge_collection = database.collection(edge_name)
        step_collection = database.collection(STEP_COLLECTION)

        for edge in edge_collection.all():
            if edge.get("type") != NEXT_RELATION:
                continue

            if edge.get("_from") != from_id:
                continue

            target = edge.get("_to", "")
            parts = target.split("/", 1)

            if len(parts) != 2:
                continue

            target_collection, next_key = parts

            if target_collection != STEP_COLLECTION:
                continue

            if not step_collection.has(next_key):
                continue

            document = step_collection.get(next_key)
            next_id = document.get("id", next_key)

            return {
                "id": next_id,
                "name": document.get("name", next_id),
                "description": document.get("description", ""),
                "step_number": step_number_of_node({
                    "id": next_id,
                    "type": document.get("type", "Arbeitsschritt"),
                }),
                "type": document.get("type", "Arbeitsschritt"),
            }

    except Exception as error:
        print(f"WARNUNG: NEXT-Schritt-Suche fehlgeschlagen: {error}")

    return None


def format_steps_for_prompt(steps, tool_name=None):
    """
    Macht aus gefundenen Schritten einen kurzen Text fuer das LLM.
    Erfindet keine Schrittnummern.
    """

    if not steps:
        if tool_name:
            return (
                f"Im Knowledge Graph wurden keine Arbeitsschritte gefunden, "
                f"die das Werkzeug „{tool_name}“ ueber REQUIRES_TOOL nutzen."
            )

        return (
            "Im Knowledge Graph wurden keine passenden Arbeitsschritte gefunden."
        )

    lines = []

    if tool_name:
        lines.append(
            f"Dokumentierte Arbeitsschritte fuer Werkzeug „{tool_name}“ "
            f"(Relation REQUIRES_TOOL). "
            f"Anzahl: {len(steps)}. Alle muessen genannt werden:"
        )
    else:
        lines.append(
            f"Dokumentierte Arbeitsschritte (Anzahl: {len(steps)}). "
            f"Alle muessen genannt werden:"
        )

    for step in steps:
        number = step.get("step_number")
        name = step.get("name") or step.get("id")

        if number is not None:
            label = f"Schritt {number}: {name}"
        else:
            label = f"{name}"

        description = step.get("description")

        if isinstance(description, str) and description.strip():
            label = f"{label} — {description.strip()}"

        lines.append(f"- {label}")

    lines.append(
        "Wichtig: Nenne JEDEN dieser Schritte. Lasse keinen weg. "
        "Erfinde keine weiteren Schrittnummern oder technischen Werte."
    )

    return "\n".join(lines)


def format_steps_spoken_answer(tool_name, steps):
    """
    Baut eine klare deutsche Antwort mit ALLEN gefundenen Schritten.

    So kann das LLM keine Schritte weglassen.
    Erfindet keine Nummern, die nicht in steps stehen.
    """

    if not tool_name:
        tool_name = "dieses Werkzeug"

    if not steps:
        return (
            f"Im Knowledge Graph habe ich keine Arbeitsschritte gefunden, "
            f"in denen „{tool_name}“ benoetigt wird."
        )

    labels = []

    for step in steps:
        number = step.get("step_number")
        name = step.get("name") or step.get("id") or ""

        if number is not None:
            if name:
                labels.append(f"Schritt {number} ({name})")
            else:
                labels.append(f"Schritt {number}")
        elif name:
            labels.append(str(name))

    if not labels:
        return (
            f"Im Knowledge Graph habe ich keine Arbeitsschritte gefunden, "
            f"in denen „{tool_name}“ benoetigt wird."
        )

    count = len(labels)

    if count == 1:
        return (
            f"Du benoetigst „{tool_name}“ in {labels[0]}."
        )

    if count == 2:
        return (
            f"Du benoetigst „{tool_name}“ in {labels[0]} und {labels[1]}."
        )

    # Drei oder mehr: "Schritt 1, Schritt 2 und Schritt 5"
    head = ", ".join(labels[:-1])
    return (
        f"Du benoetigst „{tool_name}“ in {count} Arbeitsschritten: "
        f"{head} und {labels[-1]}."
    )


def combine_knowledge_texts(*parts):
    """Fuegt mehrere Wissensbloecke einfach zusammen."""

    chunks = []

    for part in parts:
        if part and str(part).strip():
            chunks.append(str(part).strip())

    return "\n\n".join(chunks)
