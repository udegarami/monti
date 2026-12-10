import json
import re

import requests


MISSING = "Dazu finde ich keine passende Information im internen Produktionswissen."
NODE_LABEL = re.compile(r"^\[([^\]]+)\]\s+(.+)$")
RELATION = re.compile(r"\s+—[A-Z0-9_]+→\s+")
WEIGHT_QUESTION = re.compile(r"\b(?:gewicht|wiegt|wiegen|kilogramm|kg)\b", re.I)
WEIGHT_EVIDENCE = re.compile(r"\b(?:gewicht|wiegt|wiegen)\b", re.I)
WEIGHT_VALUE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:kg|kilogramm|g|gramm)\b", re.I)
TORQUE_VALUE = re.compile(r"\b\d+(?:[.,]\d+)?\s*Nm\b", re.I)
PART_NUMBER = re.compile(r"\b[A-Z]{1,6}-\d+\b", re.I)


def evidence_nodes(knowledge):
    nodes = []
    for line in knowledge.splitlines():
        if not line.startswith("- "):
            continue
        for label in RELATION.split(line[2:]):
            match = NODE_LABEL.fullmatch(label)
            if match and match.groups() not in nodes:
                nodes.append(match.groups())
    return nodes


def answer_from_evidence(question, knowledge, config, on_start=None):
    """Let Qwen select existing facts. Only those facts can reach speech."""
    nodes = evidence_nodes(knowledge)
    lowered = question.casefold()
    required = []
    if WEIGHT_QUESTION.search(question):
        nodes = [
            (kind, fact) for kind, fact in nodes
            if WEIGHT_EVIDENCE.search(fact) and WEIGHT_VALUE.search(fact)
        ]
    elif "drehmoment" in lowered:
        nodes = [(kind, fact) for kind, fact in nodes
                 if kind == "Parameter" and "drehmoment" in fact.casefold() and TORQUE_VALUE.search(fact)]
        if len({match.group().replace(".", ",") for _, fact in nodes
                for match in TORQUE_VALUE.finditer(fact)}) > 1:
            return None
    elif "dichtungsring" in lowered and re.search(r"worauf|beacht|einleg|hinweis", lowered):
        nodes = [(kind, fact) for kind, fact in nodes
                 if kind in ("Anforderung", "Tätigkeit") and "dichtungsring" in fact.casefold()]
        required = [fact for kind, fact in nodes if kind == "Anforderung"]
        if not required:
            return None
    else:
        return None
    referenced_parts = {part.casefold() for part in PART_NUMBER.findall(question)}
    retrieved_parts = {part.casefold() for part in PART_NUMBER.findall(knowledge)}
    if not referenced_parts <= retrieved_parts:
        return MISSING
    if not nodes:
        return MISSING

    facts = {str(i): fact for i, (_, fact) in enumerate(nodes, 1)}
    choices = "\n".join(f"{i}. {kind}: {fact}" for i, (kind, fact) in enumerate(nodes, 1))
    prompt = (
        "Wähle die nummerierten Fakten, die die Frage direkt beantworten. "
        "Wähle keine verwandten, aber unpassenden Fakten. "
        "Fehlt der gefragte Wert oder die Antwort, wähle eine leere Liste. "
        "Bei einer Frage nach allen Schritten wähle die dokumentierten Schritte in Reihenfolge. "
        "Wähle höchstens zwei Fakten. Nimm relevante Pflicht- und Sicherheitshinweise auf. "
        'Antworte ausschließlich als JSON im Format {"facts":["1","2"]}.\n\n'
        f"Frage: {question}\n\nFakten:\n{choices}"
    )
    if on_start:
        on_start()
    try:
        response = requests.post(
            config["url"].rstrip("/") + "/api/generate",
            json={
                "model": "qwen2.5:1.5b", "prompt": prompt,
                "stream": False, "format": "json",
                "options": {"temperature": 0, "num_predict": 128, "num_ctx": config.get("num_ctx", 8192)},
            },
            timeout=config.get("timeout_seconds", 600),
        )
        response.raise_for_status()
        selected = json.loads(response.json()["response"]).get("facts")
    except (requests.RequestException, ValueError, KeyError, AttributeError) as error:
        print(f"Qwen-Faktenprüfung fehlgeschlagen: {error}", flush=True)
        return MISSING
    if not isinstance(selected, list) or len(selected) > 2:
        return MISSING
    if any(type(number) not in (str, int) or str(number) not in facts for number in selected):
        return MISSING
    chosen = dict.fromkeys([*(facts[str(number)] for number in selected), *required])
    return " ".join(fact.rstrip(".") + "." for fact in chosen) or MISSING
