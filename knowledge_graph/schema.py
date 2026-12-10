from enum import Enum


# ============================================================
# Knowledge Graph - Node Types
# ============================================================

class NodeType(str, Enum):
    MONTAGEPROZESS = "Montageprozess"
    ARBEITSSCHRITT = "Arbeitsschritt"
    TAETIGKEIT = "Tätigkeit"
    BAUTEIL = "Bauteil"
    WERKZEUG = "Werkzeug"
    BEFESTIGUNGSELEMENT = "Befestigungselement"
    VARIANTE = "Variante"
    PARAMETER = "Parameter"
    FEHLER = "Fehler"
    ANFORDERUNG = "Anforderung"
    DOKUMENT = "Dokument"


# ============================================================
# Knowledge Graph - Relation Types
# ============================================================

class RelationType(str, Enum):
    HAS_STEP = "HAS_STEP"
    NEXT = "NEXT"
    HAS_ACTIVITY = "HAS_ACTIVITY"
    USES_PART = "USES_PART"
    REQUIRES_TOOL = "REQUIRES_TOOL"
    USES_FASTENER = "USES_FASTENER"
    HAS_PARAMETER = "HAS_PARAMETER"
    HAS_VARIANT = "HAS_VARIANT"
    USES_COVER = "USES_COVER"
    CAN_CAUSE = "CAN_CAUSE"
    MUST_FULFILL = "MUST_FULFILL"
    EXTRACTED_FROM = "EXTRACTED_FROM"


# ============================================================
# Evidence Types
# ============================================================
#
# Beschreibt, wie eine Relation aus der Quelle entstanden ist.
#
# explicit:
#   Die Beziehung ist direkt aus dem Dokument ableitbar.
#
# inferred:
#   Die Beziehung wurde vom LLM aus dem vorhandenen Kontext
#   abgeleitet und steht nicht explizit in der Quelle.
# ============================================================

class EvidenceType(str, Enum):
    EXPLICIT = "explicit"
    INFERRED = "inferred"


# ============================================================
# Allowed Relation Rules
# ============================================================
#
# Format:
# RelationType -> (Source NodeType, Target NodeType)
#
# Damit können wir später prüfen, ob das LLM
# eine gültige Beziehung erzeugt hat.
# ============================================================

RELATION_RULES = {
    RelationType.HAS_STEP: (
        NodeType.MONTAGEPROZESS,
        NodeType.ARBEITSSCHRITT,
    ),

    RelationType.NEXT: (
        NodeType.ARBEITSSCHRITT,
        NodeType.ARBEITSSCHRITT,
    ),

    RelationType.HAS_ACTIVITY: (
        NodeType.ARBEITSSCHRITT,
        NodeType.TAETIGKEIT,
    ),

    RelationType.USES_PART: (
        NodeType.ARBEITSSCHRITT,
        NodeType.BAUTEIL,
    ),

    RelationType.REQUIRES_TOOL: (
        NodeType.ARBEITSSCHRITT,
        NodeType.WERKZEUG,
    ),

    RelationType.USES_FASTENER: (
        NodeType.ARBEITSSCHRITT,
        NodeType.BEFESTIGUNGSELEMENT,
    ),

    RelationType.HAS_PARAMETER: (
        NodeType.ARBEITSSCHRITT,
        NodeType.PARAMETER,
    ),

    RelationType.HAS_VARIANT: (
        NodeType.ARBEITSSCHRITT,
        NodeType.VARIANTE,
    ),

    RelationType.USES_COVER: (
        NodeType.VARIANTE,
        NodeType.BAUTEIL,
    ),

    RelationType.CAN_CAUSE: (
        NodeType.ARBEITSSCHRITT,
        NodeType.FEHLER,
    ),

    RelationType.MUST_FULFILL: (
        NodeType.ARBEITSSCHRITT,
        NodeType.ANFORDERUNG,
    ),

    RelationType.EXTRACTED_FROM: (
        NodeType.ARBEITSSCHRITT,
        NodeType.DOKUMENT,
    ),
}


# ============================================================
# Validation Helpers
# ============================================================

def is_valid_node_type(value: str) -> bool:
    """Prüft, ob ein Node-Typ in unserem Schema existiert."""
    return value in {node_type.value for node_type in NodeType}


def is_valid_relation_type(value: str) -> bool:
    """Prüft, ob eine Relation in unserem Schema existiert."""
    return value in {relation.value for relation in RelationType}


def is_valid_evidence_type(value: str) -> bool:
    """Prüft, ob ein Evidence-Typ in unserem Schema existiert."""
    return value in {evidence.value for evidence in EvidenceType}


def is_valid_relation(
    relation_type: str,
    source_type: str,
    target_type: str,
) -> bool:
    """
    Prüft, ob eine Beziehung gemäß unserem Schema erlaubt ist.

    Beispiel:
        STEP-01 --REQUIRES_TOOL--> Werkzeug
    ist gültig.

        STEP-01 --REQUIRES_TOOL--> Fehler
    ist nicht gültig.
    """

    if not is_valid_relation_type(relation_type):
        return False

    for relation_enum, (allowed_source, allowed_target) in RELATION_RULES.items():

        if relation_enum.value != relation_type:
            continue

        return (
            allowed_source.value == source_type
            and allowed_target.value == target_type
        )

    return False


# ============================================================
# Node Properties
# ============================================================

COMMON_NODE_PROPERTIES = {
    "id",
    "type",
    "name",
    "description",
    # optionale Parameter-Felder (nur bei type=Parameter)
    "value",
    "unit",
    # optional=True bei Bauteil/Variante, wenn das Dokument
    # sie als optional kennzeichnet (nicht nur wegen "optional"
    # automatisch Variante erzeugen)
    "optional",
    "source_document",
    "source_page",
    "source_text",
    "confidence",
}


# ============================================================
# Relation Properties
# ============================================================

COMMON_RELATION_PROPERTIES = {
    "type",
    "source",
    "target",
    "evidence_type",
    "confidence",
    "source_document",
    "source_page",
    "source_text",
}


# ============================================================
# Schema Information
# ============================================================

SCHEMA_VERSION = "1.2"
