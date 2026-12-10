import json
import os

import requests
import yaml


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "config.yaml"), encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


def build_prompt(question, relevant_knowledge):

    system_identity = CONFIG["llm"]["system_identity"]

    if relevant_knowledge:

        print("\nProduktionswissen wird verwendet.")

        prompt = CONFIG["llm"]["prompt_with_knowledge"].format(
            system_identity=system_identity,
            question=question,
            relevant_knowledge=relevant_knowledge
        )

    else:

        print("\nKein passendes Produktionswissen gefunden.")

        prompt = CONFIG["llm"]["prompt_without_knowledge"].format(
            system_identity=system_identity,
            question=question
        )

    return prompt


def get_answer(prompt, json_mode=False, on_delta=None, on_start=None):
    print("\nOllama erstellt eine Antwort...")

    llm_config = CONFIG["llm"]
    url = llm_config["url"].rstrip("/") + "/api/generate"

    # KG-Extraktion: genug Context + Output, sonst schneidet
    # Ollama JSON mit done_reason=length ab.
    if json_mode:
        num_predict = int(
            llm_config.get("json_num_predict", 8192)
        )
        num_ctx = int(
            llm_config.get("json_num_ctx", 16384)
        )
    else:
        num_predict = int(
            llm_config.get("num_predict", 4096)
        )
        num_ctx = int(
            llm_config.get("num_ctx", 8192)
        )

    streaming = on_delta is not None and not json_mode
    if streaming:
        prompt += (
            "\n\nFür die gesprochene Antwort: Gib die direkte Antwort in ein bis zwei "
            "kurzen Sätzen. Beginne direkt mit der wichtigsten Information in einem "
            "kurzen, vollständigen Satz. Lass Begrüßungen und Wiederholungen weg. "
            "Nenne relevante Sicherheits- und Pflichtanweisungen sofort und vollständig. "
            "Wenn ausdrücklich nach Details, allen Schritten oder einer ausführlichen "
            "Erklärung gefragt wird, erkläre es so ausführlich wie nötig. "
            "Behalte die Regeln zum internen Produktionswissen bei."
        )
    request_data = {
        "model": llm_config["model"],
        "prompt": prompt,
        "stream": streaming,
        "options": {
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "temperature": 0,
        }
    }

    if json_mode:
        request_data["format"] = "json"

    if on_start:
        on_start()
    with requests.post(
        url, json=request_data, stream=streaming,
        timeout=llm_config.get("timeout_seconds", 600),
    ) as response:
        if response.status_code != 200:
            print(f"FEHLER BEI OLLAMA: HTTP {response.status_code}")
            return None
        if streaming:
            parts = []
            for line in response.iter_lines(chunk_size=256):
                if not line:
                    continue
                result = json.loads(line)
                if result.get("error"):
                    raise RuntimeError(result["error"])
                delta = result.get("response", "")
                if delta:
                    parts.append(delta)
                    on_delta(delta)
                if result.get("done"):
                    break
            else:
                raise RuntimeError("Ollama stream ended before completion")
            answer = "".join(parts)
        else:
            result = response.json()
            answer = result.get("response", "")
    timing_fields = {
        "load": "load_duration",
        "prompt": "prompt_eval_duration",
        "generate": "eval_duration",
    }
    timings = [
        f"{label}={result[key] / 1_000_000_000:.2f}s"
        for label, key in timing_fields.items()
        if isinstance(result.get(key), (int, float))
    ]
    if timings:
        print("Ollama timing: " + ", ".join(timings), flush=True)

    if result.get("done_reason") == "length":
        print(
            "WARNUNG: Antwort wurde wegen Token-Limit "
            "abgeschnitten. JSON kann unvollständig sein."
        )

    return answer
