"""
graph_edit.py

Ablauf für Graph-Änderungen:

1) Nutzer sagt z.B.:
   "Füge Schritt 3 das Werkzeug Torx T20 hinzu."
   oder:
   "Ändere in Schritt 3 das Werkzeug Torx T20 in Torx T25."

2) Monti erkennt: das ist eine Änderung (nicht nur eine Frage)

3) Ollama macht daraus ein kleines JSON
   (Operation, Schrittnummer, Typ und Namen)

4) Es wird ein Entwurf (Draft) gebaut — noch NICHT in der DB

5) Frontend zeigt den Entwurf (Bearbeiten / Bestätigen)

6) Bei Bestätigen schreibt graph_writer.py in ArangoDB
"""

import json
import re
import time
import uuid

import llm
import rag
from graph_writer import (
    ADDABLE_TO_STEP,
    apply_add_to_step,
    apply_update_node,
    find_linked_nodes,
    find_step_by_number,
    find_steps_using_node,
    next_id_for_type,
    relation_for_node_type,
    writes_enabled,
)


# Entwürfe liegen kurz im Speicher (noch nicht in ArangoDB)
# Schlüssel = draft_id, Wert = Draft-Dictionary
DRAFTS = {}

# Nach 15 Minuten ist ein Entwurf abgelaufen
DRAFT_MAX_AGE_SECONDS = 15 * 60

# Einfache Wörter, die auf "hinzufügen" oder "ändern" hindeuten.
# Geprüft werden nur ganze Wörter ("neue" passt nicht in "erneuern").
# Das ist nur eine Vorprüfung – Ollama entscheidet danach endgültig.
WRITE_WORDS = [
    "füge",
    "fuege",
    "hinzu",
    "hinzufügen",
    "hinzufuegen",
    "ergänze",
    "ergaenze",
    "speichere",
    "neuer",
    "neues",
    "neue",
    "neuen",       # vorher über "neue" als Teilstring mit erkannt
    "neuem",
    "ändere",
    "aendere",
    "umbenenne",
    "umbenennen",  # vorher über "umbenenne" als Teilstring mit erkannt
    "korrigiere",
    "ersetze",
]

# Prompt an Ollama: Operation und Felder aus dem Satz extrahieren
EXTRACT_PROMPT = """
Du hilfst Monti bei einer Graph-Änderung.

Der Nutzer kann an einem bestehenden Arbeitsschritt:
1. etwas hinzufügen
2. einen bestehenden Eintrag global umbenennen

Erlaubte node_type Werte:
Werkzeug, Fehler, Anforderung, Tätigkeit, Parameter,
Bauteil, Befestigungselement

Beispiel HINZUFÜGEN:
{{
  "is_graph_edit": true,
  "operation": "add",
  "step_number": 3,
  "node_type": "Werkzeug",
  "name": "Torx T20",
  "description": ""
}}

Beispiel UMBENENNEN:
Nutzer: "Ändere in Schritt 3 das Werkzeug Torx T20 in Torx T25."
{{
  "is_graph_edit": true,
  "operation": "update",
  "step_number": 3,
  "node_type": "Werkzeug",
  "old_name": "Torx T20",
  "new_name": "Torx T25",
  "description": ""
}}

Wichtig:
- Bei update ist old_name der bisherige Name.
- Bei update ist new_name der neue gewünschte Name.
- Eine Umbenennung gilt global für diesen Node.

Wenn NEIN (normale Frage), antworte NUR mit:
{{
  "is_graph_edit": false
}}

Nutzertext:
{question}
"""


def looks_like_graph_edit(question):
    """
    Grobe Vorprüfung: steht im Satz ein Wort wie "füge" / "hinzu"?
    Wenn nein -> normale Frage, kein Draft.
    """

    if not question or not writes_enabled():
        return False

    text = question.lower()

    # \b = Wortgrenze, damit nur ganze Wörter zählen
    for word in WRITE_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", text):
            return True

    return False


def cleanup_old_drafts():
    """Löscht Entwürfe, die zu alt sind."""

    now = time.time()
    old_ids = []

    for draft_id, draft in DRAFTS.items():
        if now - draft.get("created_at", 0) > DRAFT_MAX_AGE_SECONDS:
            old_ids.append(draft_id)

    for draft_id in old_ids:
        del DRAFTS[draft_id]


def get_draft(draft_id):
    """Holt einen Entwurf aus dem Speicher."""

    cleanup_old_drafts()

    return DRAFTS.get(draft_id)


def normalize_name(name):
    """Macht Namen vergleichbar (klein, ohne führende Leerzeichen)."""

    if name is None:
        return ""

    return str(name).strip().lower()


def find_node_for_update(step_id, node_type, old_name):
    """
    Findet den bestehenden Node, den der Nutzer umbenennen möchte.

    Zuerst suchen wir eine genaue Übereinstimmung.
    Danach erlauben wir eine Teil-Übereinstimmung.
    """

    linked_nodes = find_linked_nodes(step_id, node_type)
    wanted = normalize_name(old_name)

    exact_matches = []

    for node in linked_nodes:
        if normalize_name(node.get("name")) == wanted:
            exact_matches.append(node)

    if len(exact_matches) == 1:
        return exact_matches[0], linked_nodes

    partial_matches = []

    if wanted != "":
        for node in linked_nodes:
            current_name = normalize_name(node.get("name"))

            if wanted in current_name or current_name in wanted:
                partial_matches.append(node)

    if len(partial_matches) == 1:
        return partial_matches[0], linked_nodes

    # Wenn am Schritt nur ein Node dieses Typs existiert,
    # ist die Auswahl trotzdem eindeutig.
    if len(linked_nodes) == 1:
        return linked_nodes[0], linked_nodes

    return None, linked_nodes


def format_draft_message(draft):
    """Baut den Text, den Monti dem Nutzer vorliest / zeigt."""

    if draft["operation"] == "update_node":
        update_node = draft["update_node"]

        text = "Ich würde Folgendes im Wissensgraph ändern:\n\n"
        text += "Typ: " + draft["node_type"] + "\n"
        text += "Bisheriger Name: " + draft["old_name"] + "\n"
        text += "Neuer Name: " + update_node["name"] + "\n"

        description = update_node.get("description", "")

        if description:
            text += "Beschreibung: " + description + "\n"

        affected_steps = draft.get("affected_steps", [])

        if len(affected_steps) > 1:
            step_names = [step["name"] for step in affected_steps]

            text += "\nAchtung: Dieser Eintrag wird auch in diesen "
            text += "Schritten verwendet:\n"
            text += ", ".join(step_names) + "\n"

        text += "\nDie ID und alle Verknüpfungen bleiben gleich.\n"
        text += "Bitte prüfe die Angaben."

        return text

    add_node = draft["add_node"]
    description = add_node.get("description", "")

    if description is None:
        description = ""

    description = description.strip()

    text = "Ich würde Folgendes in den Wissensgraph einfügen:\n\n"
    text += "Schritt: " + draft["step_id"] + " — " + draft["step_name"] + "\n"
    text += "Neuer Eintrag: " + add_node["type"] + "\n"
    text += "Name: " + add_node["name"] + "\n"

    if description != "":
        text += "Beschreibung: " + description + "\n"

    text += "Verknüpfung: " + draft["add_relation"]["type"] + "\n"
    text += "Neue ID (geplant): " + draft["new_node_id"] + "\n\n"
    text += "Bitte prüfe die Angaben.\n"
    text += "Bestätigen = speichern, Bearbeiten = korrigieren."

    return text


def parse_json_from_llm(raw_text):
    """
    Liest JSON aus der Ollama-Antwort.
    Manchmal kommt Text drumherum — dann suchen wir { ... }.
    """

    if not raw_text:
        return None

    text = raw_text.strip()

    # Falls Markdown-Codeblock: ```json ... ```
    if text.startswith("```"):
        text = text.replace("```json", "")
        text = text.replace("```", "")
        text = text.strip()

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Fallback: erstes { ... } im Text suchen
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match is None:
        return None

    try:
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        return None

    return None


def try_create_draft_from_question(question):
    """
    Versucht aus der Nutzerfrage einen Entwurf zu bauen.

    Rückgabe:
    - (draft, None)           -> Entwurf fertig, UI kann Confirm zeigen
    - (None, None)            -> normale Frage, kein Graph-Edit
    - (None, "Fehlermeldung") -> sah nach Edit aus, aber Angaben unklar
    """

    # looks_like_graph_edit() prüft auch allow_writes in config.yaml
    if not looks_like_graph_edit(question):
        return None, None

    # 1) Ollama: Felder aus dem Satz holen
    prompt = EXTRACT_PROMPT.format(question=question)
    raw = llm.get_answer(prompt, json_mode=True)
    data = parse_json_from_llm(raw)

    if data is None:
        return None, (
            "Ich habe eine Änderungsabsicht erkannt, "
            "konnte die Angaben aber nicht sicher lesen. "
            "Bitte formuliere z. B.: "
            "Füge Schritt 3 das Werkzeug Torx T20 hinzu."
        )

    # 2) War es doch nur eine normale Frage?
    if data.get("is_graph_edit") is not True:
        return None, None

    # Alles außer "update" wird als "add" behandelt
    operation = data.get("operation", "add")
    step_number = data.get("step_number")
    node_type = data.get("node_type")

    # 3) Schrittnummer muss eine Zahl sein
    try:
        step_number = int(step_number)
    except (TypeError, ValueError):
        return None, (
            "Welchen Schritt meinst du? "
            "Bitte nenne die Schrittnummer, z. B. Schritt 3."
        )

    # 4) Node-Typ erlaubt?
    if node_type not in ADDABLE_TO_STEP:
        allowed = ", ".join(sorted(ADDABLE_TO_STEP.keys()))
        return None, (
            "Typ '" + str(node_type) + "' kann ich so noch nicht "
            "an einen Schritt hängen. Erlaubt: " + allowed
        )

    # 5) Schritt in ArangoDB finden
    step = find_step_by_number(step_number)

    if step is None:
        return None, (
            "Arbeitsschritt " + str(step_number) + " habe ich "
            "im Wissensgraph nicht gefunden."
        )

    # 6) Eindeutige ID für den temporären Entwurf
    draft_id = uuid.uuid4().hex

    # ---------------------------------------------------------
    # UPDATE: bestehenden Node global umbenennen
    # ---------------------------------------------------------

    if operation == "update":
        old_name = str(data.get("old_name") or "").strip()
        new_name = str(data.get("new_name") or "").strip()
        new_description = str(data.get("description") or "").strip()

        if new_name == "":
            return None, (
                "Wie soll der neue Name lauten? "
                "Bitte alten und neuen Namen nennen."
            )

        node, linked_nodes = find_node_for_update(
            step["id"],
            node_type,
            old_name,
        )

        if node is None:
            names = [linked_node["name"] for linked_node in linked_nodes]

            if len(names) == 0:
                return None, (
                    "In Schritt "
                    + str(step_number)
                    + " habe ich keinen Eintrag vom Typ "
                    + str(node_type)
                    + " gefunden."
                )

            return None, (
                "Ich konnte den Eintrag nicht eindeutig finden. "
                "In diesem Schritt gibt es: "
                + ", ".join(names)
                + ". Bitte nenne den bisherigen Namen genauer."
            )

        # Leere Beschreibung bedeutet: bisherige Beschreibung behalten.
        if new_description == "":
            new_description = node.get("description", "")

        affected_steps = find_steps_using_node(
            node["id"],
            node_type,
        )

        draft = {
            "draft_id": draft_id,
            "created_at": time.time(),
            "operation": "update_node",
            "step_id": step["id"],
            "step_name": step["name"],
            "step_number": step_number,
            "node_id": node["id"],
            "node_type": node_type,
            "old_name": node["name"],
            "old_description": node.get("description", ""),
            "update_node": {
                "name": new_name,
                "description": new_description,
            },
            "affected_steps": affected_steps,
        }

        DRAFTS[draft_id] = draft
        return draft, None

    # ---------------------------------------------------------
    # ADD: neuen Node an den Schritt hängen
    # ---------------------------------------------------------

    name = str(data.get("name") or "").strip()
    description = str(data.get("description") or "").strip()

    if name == "":
        return None, (
            "Wie soll der neue Eintrag heißen? "
            "Bitte den Namen mit angeben."
        )

    relation_type = relation_for_node_type(node_type)
    new_node_id = next_id_for_type(node_type)

    draft = {
        "draft_id": draft_id,
        "created_at": time.time(),
        "operation": "add_to_step",
        "step_id": step["id"],
        "step_name": step["name"],
        "step_number": step_number,
        "new_node_id": new_node_id,
        "add_node": {
            "type": node_type,
            "name": name,
            "description": description,
        },
        "add_relation": {
            "type": relation_type,
            "source": step["id"],
            "target": new_node_id,
        },
    }

    DRAFTS[draft_id] = draft
    return draft, None


def cancel_draft(draft_id):
    """Nutzer hat Abbrechen gedrückt — Entwurf verwerfen."""

    cleanup_old_drafts()

    return DRAFTS.pop(draft_id, None) is not None


def confirm_draft(draft_id, edits=None):
    """
    Nutzer hat Bestätigen gedrückt.
    Optional: Name/Beschreibung wurden vorher bearbeitet.
    Dann speichern wir in ArangoDB.
    """

    draft = get_draft(draft_id)

    if draft is None:
        raise ValueError(
            "Entwurf nicht gefunden oder abgelaufen. "
            "Bitte die Änderung erneut sagen."
        )

    # Wo liegen die editierbaren Felder?
    if draft["operation"] == "update_node":
        editable_node = draft["update_node"]
    else:
        editable_node = draft["add_node"]

    # Edits aus dem Frontend übernehmen
    if edits is not None:
        if "name" in edits:
            new_name = edits["name"]
            if isinstance(new_name, str) and new_name.strip() != "":
                editable_node["name"] = new_name.strip()

        if "description" in edits:
            new_desc = edits["description"]
            if isinstance(new_desc, str):
                editable_node["description"] = new_desc.strip()

    # Jetzt wirklich in die DB schreiben
    if draft["operation"] == "update_node":
        result = apply_update_node(draft)
    else:
        result = apply_add_to_step(draft)

    # Entwurf aus dem Speicher löschen
    DRAFTS.pop(draft_id, None)

    # RAG-Cache leeren, damit neue Nodes gefunden werden
    rag.invalidate_graph_cache()

    return result
