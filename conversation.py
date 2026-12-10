"""
conversation.py

Einfacher Gespraechskontext fuer Monti (Bachelorarbeit).

- Merkt sich pro Conversation das aktuelle Werkzeug / den aktuellen Schritt
- Erkennt einfache Absichten (Intent) mit Schluesselwoertern
- Loest deutsche Verweise wie "das", "den", "dieses Werkzeug" auf

Kein LLM, keine Datenbank – nur ein Dictionary im Speicher.
"""

import re
import time


# Nach 30 Minuten gilt der Kontext als veraltet
MEMORY_MAX_AGE_SECONDS = 30 * 60

# conversation_id -> {current_tool, current_tool_type, current_step_id, ...}
SESSION_MEMORY = {}


# ------------------------------------------------------------
# Intent-Typen (einfache Schluesselwoerter)
# ------------------------------------------------------------

INTENT_IDENTIFY_OBJECT = "IDENTIFY_OBJECT"
INTENT_RECALL_TOOL = "RECALL_TOOL"
INTENT_FIND_USAGE = "FIND_USAGE"
INTENT_EXPLAIN_USAGE = "EXPLAIN_USAGE"
INTENT_FIND_NEXT_STEP = "FIND_NEXT_STEP"
INTENT_GENERAL = "GENERAL_QUESTION"


# Pronomen / Verweise auf das zuletzt gezeigte Objekt.
# Es wird nur nach ganzen Woertern gesucht (siehe question_uses_object_reference).
REFERENCE_PHRASES = [
    "dieses werkzeug",
    "dieses teil",
    "dieses bauteil",
    "diesen schluessel",
    "diesen schlüssel",
    "damit",
    "davon",
    "den",
    "das",
    "die",
    "es",
    "ihn",
]


def normalize_text(text):
    """Macht Text vergleichbar (klein, trim)."""

    if not text:
        return ""

    return text.strip().lower()


def get_conversation_id(request_args):
    """
    Conversation-ID aus der Anfrage.

    Die Frontend-session aendert sich bei jedem Tastendruck
    (nur fuer STT-Abbruch). Fuer Kontext nutzen wir optional
    ?conversation=... oder den Standardwert "default".

    request_args darf sein:
    - Flask request.args (hat .get)
    - ein normales dict
    - None
    """

    if request_args is None:
        return "default"

    # Direkt eine ID als String uebergeben
    if isinstance(request_args, str):
        value = request_args.strip()
        return value if value else "default"

    # Flask request.args und dict haben beide .get()
    value = None

    if hasattr(request_args, "get"):
        value = request_args.get("conversation")

    if value is None or not str(value).strip():
        return "default"

    return str(value).strip()


# Alias (wird aktuell nirgends genutzt): falls aeltere Aufrufe einen anderen Namen erwarten
get_session_conversation_id = get_conversation_id


# Funktionen/Konstanten, die server.py braucht (Interface-Check)
SERVER_REQUIRED_API = (
    "get_conversation_id",
    "get_memory",
    "set_tool",
    "set_step",
    "detect_intent",
    "is_recall_question",
    "resolve_current_tool",
    "question_uses_object_reference",
    "INTENT_IDENTIFY_OBJECT",
    "INTENT_RECALL_TOOL",
    "INTENT_FIND_USAGE",
    "INTENT_EXPLAIN_USAGE",
    "INTENT_FIND_NEXT_STEP",
    "INTENT_GENERAL",
)


def _empty_memory():
    """Neuer, leerer Kontext fuer eine Conversation."""

    return {
        "current_tool": None,
        "current_tool_type": None,
        "current_step_id": None,
        "current_step_name": None,
        "updated_at": time.time(),
    }


def cleanup_old_memory():
    """Loescht Eintraege aelter als 30 Minuten."""

    now = time.time()
    old_ids = []

    for conversation_id, memory in SESSION_MEMORY.items():
        updated_at = memory.get("updated_at", 0)

        if now - updated_at > MEMORY_MAX_AGE_SECONDS:
            old_ids.append(conversation_id)

    for conversation_id in old_ids:
        del SESSION_MEMORY[conversation_id]


def get_memory(conversation_id):
    """Holt den Kontext fuer eine Conversation (oder leeren Kontext)."""

    cleanup_old_memory()

    if conversation_id not in SESSION_MEMORY:
        return _empty_memory()

    return dict(SESSION_MEMORY[conversation_id])


def set_tool(conversation_id, tool_name, tool_type="Werkzeug"):
    """
    Speichert das aktuelle Werkzeug / Bauteil.

    Nur aufrufen, wenn die Identifikation sicher ist
    (Name stimmt mit einem Graph-Knoten ueberein).
    """

    if not tool_name or not str(tool_name).strip():
        return

    cleanup_old_memory()

    memory = SESSION_MEMORY.get(conversation_id, _empty_memory())
    memory["current_tool"] = str(tool_name).strip()
    memory["current_tool_type"] = tool_type or "Werkzeug"
    memory["updated_at"] = time.time()
    SESSION_MEMORY[conversation_id] = memory


def set_step(conversation_id, step_id, step_name=None):
    """Speichert den aktuellen Arbeitsschritt fuer Folgefragen."""

    if not step_id:
        return

    cleanup_old_memory()

    memory = SESSION_MEMORY.get(conversation_id, _empty_memory())
    memory["current_step_id"] = step_id
    memory["current_step_name"] = step_name
    memory["updated_at"] = time.time()
    SESSION_MEMORY[conversation_id] = memory


def clear_memory(conversation_id):
    """Loescht den Kontext einer Conversation."""

    if conversation_id in SESSION_MEMORY:
        del SESSION_MEMORY[conversation_id]


def is_recall_question(question):
    """
    True bei Rueckfragen zum zuletzt erkannten Werkzeug.

    Beispiele:
    - Was war das fuer ein Werkzeug nochmal?
    - Welches Werkzeug war das?
    - Wie hiess das Werkzeug?
    - Was war das gerade?
    """

    text = normalize_text(question)

    if not text:
        return False

    recall_patterns = [
        r"\bwas war das für ein werkzeug\b",
        r"\bwas war das fuer ein werkzeug\b",
        r"\bwas für ein werkzeug war das\b",
        r"\bwas fuer ein werkzeug war das\b",
        r"\bwelches werkzeug war das\b",
        r"\bwelches werkzeug war das nochmal\b",
        r"\bwie hie(?:ss|ß) das werkzeug\b",
        r"\bwie hie(?:ss|ß) das\b",
        r"\bwas war das gerade\b",
        r"\bwas war das nochmal\b",
        r"\bwerkzeug nochmal\b",
        r"\bnochmal.*werkzeug\b",
        r"\bnochmals.*werkzeug\b",
    ]

    for pattern in recall_patterns:
        if re.search(pattern, text):
            return True

    return False


def detect_intent(question):
    """
    Einfache Intent-Erkennung mit Schluesselwoertern.
    Kein zusaetzlicher LLM-Aufruf.
    """

    text = normalize_text(question)

    if not text:
        return INTENT_GENERAL

    # Zuerst Rueckfragen zum gemerkten Werkzeug
    # (sonst wuerde "welches Werkzeug war das?" als IDENTIFY gelten)
    if is_recall_question(question):
        return INTENT_RECALL_TOOL

    # Was ist das? / Welches Werkzeug ist das?
    identify_patterns = [
        r"\bwas ist das\b",
        r"\bwas siehst du\b",
        r"\bwas habe ich hier\b",
        r"\bwelches werkzeug\b",
        r"\bwelches teil\b",
        r"\berkenne\b",
        r"\bidentifiziere\b",
    ]

    for pattern in identify_patterns:
        if re.search(pattern, text):
            return INTENT_IDENTIFY_OBJECT

    # Wo benutze ich das? / In welchen Schritten?
    usage_patterns = [
        r"\bwo (muss|soll|kann|darf) ich\b",
        r"\bwo benutze ich\b",
        r"\bwo nutze ich\b",
        r"\bwo brauche ich\b",
        r"\bwo verwende ich\b",
        r"\bin welchen schritten\b",
        r"\bin welchem schritt\b",
        r"\bwann brauche ich\b",
        r"\bwofür brauche ich\b",
        r"\bwofuer brauche ich\b",
    ]

    for pattern in usage_patterns:
        if re.search(pattern, text):
            return INTENT_FIND_USAGE

    # Wie benutze ich ...?
    explain_patterns = [
        r"\bwie (benutze|verwende|nutze) ich\b",
        r"\bwie funktioniert\b",
        r"\bwie gehe ich vor\b",
        r"\berklaer(e|ung)?\b",
        r"\berklär(e|ung)?\b",
        r"\banleitung\b",
    ]

    for pattern in explain_patterns:
        if re.search(pattern, text):
            return INTENT_EXPLAIN_USAGE

    # Was mache ich danach?
    next_patterns = [
        r"\bdanach\b",
        r"\bals nächstes\b",
        r"\bals naechstes\b",
        r"\bnächster schritt\b",
        r"\bnaechster schritt\b",
        r"\bweiter(er)? schritt\b",
        r"\bwas mache ich (dann|danach|als nächstes|als naechstes)\b",
    ]

    for pattern in next_patterns:
        if re.search(pattern, text):
            return INTENT_FIND_NEXT_STEP

    return INTENT_GENERAL


def question_uses_object_reference(question):
    """True, wenn die Frage auf ein zuvor genanntes Objekt verweist."""

    text = normalize_text(question)

    if not text:
        return False

    for phrase in REFERENCE_PHRASES:
        # \b = Wortgrenze: "es" passt nur als ganzes Wort,
        # nicht mehr in "fest" oder "dass"
        if re.search(r"\b" + re.escape(phrase) + r"\b", text):
            return True

    return False


def resolve_tool_from_question(question, known_tool_names):
    """
    Sucht einen bekannten Werkzeugnamen direkt in der Frage.

    known_tool_names: Liste von Strings aus dem Graph (z.B. kg_tools.name)
    Gibt den Treffer zurueck oder None.
    """

    if not question or not known_tool_names:
        return None

    text = normalize_text(question)
    best = None

    # Laengere Namen zuerst
    sorted_names = sorted(
        known_tool_names,
        key=lambda name: len(name or ""),
        reverse=True,
    )

    for name in sorted_names:
        if not name:
            continue

        name_norm = normalize_text(name)

        if len(name_norm) < 3:
            continue

        if name_norm in text:
            best = name
            break

    return best


def match_tool_in_visual_context(visual_context, known_tool_names):
    """
    Versucht, im VLM-Text einen bekannten Werkzeugnamen zu finden.

    Nur sichere Treffer: der Name muss im Visual-Text vorkommen.
    Unklare Beschreibungen speichern wir nicht als current_tool.
    """

    if not visual_context or not known_tool_names:
        return None

    text = normalize_text(visual_context)
    best = None
    best_len = 0

    for name in known_tool_names:
        if not name:
            continue

        name_norm = normalize_text(name)

        if len(name_norm) < 3:
            continue

        if name_norm in text and len(name_norm) > best_len:
            best = name
            best_len = len(name_norm)

    return best


def resolve_current_tool(question, visual_context, conversation_id, known_tool_names):
    """
    Bestimmt das Werkzeug fuer diese Frage.

    Reihenfolge:
    1) Expliziter Name in der Frage
    2) Bei Rueckfragen: gespeichertes Werkzeug (VLM nicht ueberschreiben)
    3) Sichere Erkennung aus dem VLM-Text
    4) Gespeicherter Kontext (bei Verweisen wie "den" / "das")
    """

    from_question = resolve_tool_from_question(question, known_tool_names)

    if from_question:
        set_tool(conversation_id, from_question, "Werkzeug")
        return from_question, "question"

    memory = get_memory(conversation_id)
    stored_tool = memory.get("current_tool")

    # Rueckfrage: immer das gemerkte Werkzeug, kein unsicheres VLM
    if is_recall_question(question):
        if stored_tool:
            return stored_tool, "memory"
        return None, None

    from_visual = match_tool_in_visual_context(
        visual_context,
        known_tool_names,
    )

    if from_visual:
        # Folgefrage mit "den"/"das": gemerktes Werkzeug behalten,
        # auch wenn die Brille gerade etwas anderes Unklares zeigt.
        intent = detect_intent(question)
        if (
            stored_tool
            and intent in (
                INTENT_FIND_USAGE,
                INTENT_EXPLAIN_USAGE,
                INTENT_FIND_NEXT_STEP,
            )
            and question_uses_object_reference(question)
        ):
            return stored_tool, "memory"

        set_tool(conversation_id, from_visual, "Werkzeug")
        return from_visual, "visual"

    if question_uses_object_reference(question) and stored_tool:
        return stored_tool, "memory"

    if stored_tool:
        return stored_tool, "memory_available"

    return None, None
