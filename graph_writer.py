"""
graph_writer.py

Dieses Modul speichert neue Einträge im Knowledge Graph (ArangoDB).

Dieses Modul kann:
- einen neuen Node anlegen und mit einem Schritt verknüpfen
- einen bestehenden Node global umbenennen

Datenformat wie in knowledge_graph/build_graph.py:
- Node-Dokument: {"_key": "W003", "id": "W003", "type": ..., "name": ...}
  (_key und id sind immer gleich)
- Kante in kg_relations: {"_from": "kg_steps/S003", "_to": "kg_tools/W003",
  "type": "REQUIRES_TOOL", "source": "S003", "target": "W003"}
"""

import os
import re

import yaml

from knowledge_graph.schema import is_valid_node_type, is_valid_relation


# ------------------------------------------------------------
# Config laden (gleiche Datei wie der Rest von Monti)
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


# Welcher Node-Typ liegt in welcher ArangoDB Collection?
# (muss gleich sein wie NODE_COLLECTIONS in knowledge_graph/build_graph.py)
NODE_COLLECTIONS = {
    "Dokument": "kg_documents",
    "Montageprozess": "kg_processes",
    "Arbeitsschritt": "kg_steps",
    "Tätigkeit": "kg_activities",
    "Bauteil": "kg_parts",
    "Befestigungselement": "kg_fasteners",
    "Werkzeug": "kg_tools",
    "Variante": "kg_variants",
    "Parameter": "kg_parameters",
    "Fehler": "kg_errors",
    "Anforderung": "kg_requirements",
}

# Prefix für neue IDs, z.B. Werkzeug -> W001, W002, ...
ID_PREFIXES = {
    "Dokument": "D",
    "Montageprozess": "P",
    "Arbeitsschritt": "S",
    "Tätigkeit": "T",
    "Bauteil": "B",
    "Befestigungselement": "F",
    "Werkzeug": "W",
    "Variante": "V",
    "Parameter": "PAR",
    "Fehler": "ERR",
    "Anforderung": "REQ",
}

# Was darf an einen Arbeitsschritt gehängt werden?
# Node-Typ -> Relation-Typ
ADDABLE_TO_STEP = {
    "Werkzeug": "REQUIRES_TOOL",
    "Fehler": "CAN_CAUSE",
    "Anforderung": "MUST_FULFILL",
    "Tätigkeit": "HAS_ACTIVITY",
    "Parameter": "HAS_PARAMETER",
    "Bauteil": "USES_PART",
    "Befestigungselement": "USES_FASTENER",
}


def writes_enabled():
    """Prüft in config.yaml, ob Schreiben erlaubt ist."""

    kg = CONFIG.get("knowledge_graph", {})
    return bool(kg.get("allow_writes", False))


def get_db():
    """Holt die ArangoDB-Verbindung (gleich wie in rag.py)."""

    # Import erst hier, damit es keinen Kreis-Import
    # graph_edit -> graph_writer -> rag gibt.
    import rag

    return rag.get_arango_db()


def relation_for_node_type(node_type):
    """Gibt die passende Relation für einen Node-Typ zurück."""

    return ADDABLE_TO_STEP.get(node_type)


def get_number_from_id(node_id):
    """
    Liest die Zahl am Ende einer ID.
    Beispiel: S003 -> 3, W012 -> 12
    """

    match = re.search(r"(\d+)$", node_id)

    if match is None:
        return None

    return int(match.group(1))


def find_step_by_number(step_number):
    """
    Sucht einen Arbeitsschritt anhand der Nummer.
    Beispiel: 3 findet den Node mit ID S003.
    """

    if step_number < 1:
        return None

    db = get_db()
    collection = db.collection(NODE_COLLECTIONS["Arbeitsschritt"])

    found = []

    for document in collection.all():
        node_id = document.get("id")

        if node_id is None:
            node_id = document.get("_key")

        if not isinstance(node_id, str):
            continue

        number = get_number_from_id(node_id.strip())

        if number != step_number:
            continue

        found.append({
            "id": node_id,
            "type": "Arbeitsschritt",
            "name": document.get("name", node_id),
            "description": document.get("description"),
        })

    if len(found) == 0:
        return None

    # Wenn mehrere passen, nimm die erste ID alphabetisch
    found.sort(key=lambda item: item["id"])
    return found[0]


def find_step_by_id(step_id):
    """Sucht einen Arbeitsschritt direkt über die ID, z.B. S003."""

    db = get_db()
    collection = db.collection(NODE_COLLECTIONS["Arbeitsschritt"])

    if not collection.has(step_id):
        return None

    document = collection.get(step_id)

    return {
        "id": document.get("id", step_id),
        "type": "Arbeitsschritt",
        "name": document.get("name", step_id),
        "description": document.get("description"),
    }


def next_id_for_type(node_type):
    """
    Erzeugt die nächste freie ID für einen Typ.
    Beispiel: gibt es schon W001 und W002 -> neue ID ist W003.
    """

    prefix = ID_PREFIXES[node_type]
    db = get_db()
    collection = db.collection(NODE_COLLECTIONS[node_type])

    highest = 0

    for document in collection.all():
        node_id = document.get("id")

        if node_id is None:
            node_id = document.get("_key")

        if not isinstance(node_id, str):
            continue

        if not node_id.startswith(prefix):
            continue

        number = get_number_from_id(node_id)

        if number is None:
            continue

        if number > highest:
            highest = number

    new_number = highest + 1

    # Immer 3 Stellen: 1 -> 001, 12 -> 012
    return prefix + str(new_number).zfill(3)


def find_linked_nodes(step_id, node_type):
    """
    Findet alle Nodes eines Typs, die mit einem Schritt verbunden sind.

    Beispiel:
    find_linked_nodes("S003", "Werkzeug")
    -> alle Werkzeuge von Schritt 3
    """

    relation_type = relation_for_node_type(node_type)

    if relation_type is None:
        return []

    db = get_db()
    edge_name = CONFIG["knowledge_graph"]["edge_collection"]
    edge_collection = db.collection(edge_name)
    node_collection = db.collection(NODE_COLLECTIONS[node_type])

    step_arango_id = NODE_COLLECTIONS["Arbeitsschritt"] + "/" + step_id
    linked_nodes = []

    for edge in edge_collection.all():
        if edge.get("_from") != step_arango_id:
            continue

        if edge.get("type") != relation_type:
            continue

        target = edge.get("_to", "")
        target_parts = target.split("/", 1)

        if len(target_parts) != 2:
            continue

        target_collection = target_parts[0]
        target_key = target_parts[1]

        if target_collection != NODE_COLLECTIONS[node_type]:
            continue

        if not node_collection.has(target_key):
            continue

        document = node_collection.get(target_key)

        linked_nodes.append({
            "id": document.get("id", target_key),
            "type": document.get("type", node_type),
            "name": document.get("name", target_key),
            "description": document.get("description", ""),
        })

    return linked_nodes


def find_steps_using_node(node_id, node_type):
    """
    Findet alle Arbeitsschritte, die den Node verwenden.
    Das ist wichtig, weil eine Umbenennung global gilt.
    """

    db = get_db()
    edge_name = CONFIG["knowledge_graph"]["edge_collection"]
    edge_collection = db.collection(edge_name)

    node_arango_id = NODE_COLLECTIONS[node_type] + "/" + node_id
    step_collection = db.collection(NODE_COLLECTIONS["Arbeitsschritt"])
    steps = []

    for edge in edge_collection.all():
        if edge.get("_to") != node_arango_id:
            continue

        source = edge.get("_from", "")
        source_parts = source.split("/", 1)

        if len(source_parts) != 2:
            continue

        source_collection = source_parts[0]
        step_id = source_parts[1]

        if source_collection != NODE_COLLECTIONS["Arbeitsschritt"]:
            continue

        if not step_collection.has(step_id):
            continue

        document = step_collection.get(step_id)

        steps.append({
            "id": document.get("id", step_id),
            "name": document.get("name", step_id),
        })

    steps.sort(key=lambda item: item["id"])
    return steps


def apply_update_node(draft):
    """
    Ändert Name/Beschreibung eines bestehenden Nodes.

    Die ID und alle Relations bleiben gleich.
    Darum ist die Änderung automatisch in allen verbundenen
    Arbeitsschritten sichtbar.
    """

    if not writes_enabled():
        raise RuntimeError(
            "Schreiben ist aus. Setze allow_writes: true in config.yaml"
        )

    node_id = draft["node_id"]
    node_type = draft["node_type"]
    update_node = draft["update_node"]

    new_name = update_node.get("name", "").strip()
    new_description = update_node.get("description", "")

    if new_description is None:
        new_description = ""
    else:
        new_description = new_description.strip()

    if not is_valid_node_type(node_type):
        raise ValueError("Ungültiger Node-Typ: " + str(node_type))

    if node_type not in NODE_COLLECTIONS:
        raise ValueError("Keine Collection für Typ: " + str(node_type))

    if new_name == "":
        raise ValueError("Der neue Name darf nicht leer sein.")

    db = get_db()
    collection = db.collection(NODE_COLLECTIONS[node_type])

    if not collection.has(node_id):
        raise ValueError("Node nicht gefunden: " + str(node_id))

    # Bestehendes Dokument laden, damit andere Felder erhalten bleiben.
    document = collection.get(node_id)
    old_name = document.get("name", node_id)

    document["name"] = new_name

    if new_description == "":
        document.pop("description", None)
    else:
        document["description"] = new_description

    collection.replace(document)

    return {
        "operation": "update_node",
        "node_id": node_id,
        "node_type": node_type,
        "old_name": old_name,
        "node_name": new_name,
        "affected_steps": draft.get("affected_steps", []),
    }


def apply_add_to_step(draft):
    """
    Speichert den Entwurf in ArangoDB:
    1) neuen Node anlegen
    2) Relation vom Arbeitsschritt zum neuen Node anlegen
    """

    if not writes_enabled():
        raise RuntimeError(
            "Schreiben ist aus. Setze allow_writes: true in config.yaml"
        )

    step_id = draft["step_id"]
    add_node = draft["add_node"]
    relation_type = draft["add_relation"]["type"]

    node_type = add_node["type"]
    node_name = add_node["name"].strip()
    description = add_node.get("description", "")

    if description is None:
        description = ""
    else:
        description = description.strip()

    # ---- Prüfungen ----

    if not is_valid_node_type(node_type):
        raise ValueError("Ungültiger Node-Typ: " + str(node_type))

    if node_type not in ADDABLE_TO_STEP:
        raise ValueError(
            "Dieser Typ kann nicht an einen Schritt gehängt werden: "
            + str(node_type)
        )

    if node_name == "":
        raise ValueError("Name darf nicht leer sein.")

    step = find_step_by_id(step_id)

    if step is None:
        raise ValueError("Arbeitsschritt nicht gefunden: " + str(step_id))

    if not is_valid_relation(relation_type, "Arbeitsschritt", node_type):
        raise ValueError(
            "Ungültige Relation: "
            + relation_type
            + " (Arbeitsschritt -> "
            + node_type
            + ")"
        )

    # ---- Neue ID ----

    db = get_db()
    node_collection = db.collection(NODE_COLLECTIONS[node_type])

    if "new_node_id" in draft and draft["new_node_id"]:
        new_id = draft["new_node_id"]
    else:
        new_id = next_id_for_type(node_type)

    # Die ID wurde schon beim Entwurf geplant. Wurde sie inzwischen
    # vergeben, nehmen wir die nächste freie ID (nichts überschreiben).
    if node_collection.has(new_id):
        new_id = next_id_for_type(node_type)

    # ---- Node speichern ----

    document = {
        "_key": new_id,
        "id": new_id,
        "type": node_type,
        "name": node_name,
    }

    if description != "":
        document["description"] = description

    node_collection.insert(document)

    # ---- Relation (Edge) speichern ----

    edge_name = CONFIG["knowledge_graph"]["edge_collection"]
    edge_collection = db.collection(edge_name)

    # In ArangoDB: Collection/Key
    from_id = NODE_COLLECTIONS["Arbeitsschritt"] + "/" + step_id
    to_id = NODE_COLLECTIONS[node_type] + "/" + new_id
    # Gleiches Format wie build_graph.py: RELATION_QUELLE_ZIEL
    edge_key = relation_type + "_" + step_id + "_" + new_id

    edge_document = {
        "_key": edge_key,
        "_from": from_id,
        "_to": to_id,
        "type": relation_type,
        "source": step_id,
        "target": new_id,
    }

    if edge_collection.has(edge_key):
        edge_collection.replace(edge_document)
    else:
        edge_collection.insert(edge_document)

    return {
        "step_id": step_id,
        "node_id": new_id,
        "node_type": node_type,
        "node_name": node_name,
        "relation_type": relation_type,
        "edge_key": edge_key,
    }
