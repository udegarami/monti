"""Persistent, operator-confirmed assembly workflow.

Visual observations are evidence only. This module deliberately has no path from
an observation to a completed step; completion always requires an operator call.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Any, Iterator
from urllib.parse import urlsplit
from uuid import uuid4


class DomainError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise DomainError("Die Daten müssen gültige, endliche JSON-Werte enthalten.") from exc


def _text(value: Any, field: str, limit: int, *, empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > limit:
        raise DomainError(f"{field} muss Text mit höchstens {limit} Zeichen sein.")
    if not empty and not value.strip():
        raise DomainError(f"{field} darf nicht leer sein.")
    if "\x00" in value:
        raise DomainError(f"{field} darf keine Nullzeichen enthalten.")
    return value


def _identifier(value: Any, field: str) -> str:
    value = _text(value, field, 64)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise DomainError(f"{field} darf nur Buchstaben, Ziffern, Unterstriche oder Bindestriche enthalten.")
    return value


def _object(value: Any, field: str, keys: set[str], optional: set[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise DomainError(f"{field} muss ein Objekt sein.")
    if keys - set(value) or set(value) - keys - optional:
        missing = keys - set(value)
        extra = set(value) - keys - optional
        detail = []
        if missing:
            detail.append("fehlt: " + ", ".join(sorted(missing)))
        if extra:
            detail.append("unbekannt: " + ", ".join(sorted(str(key) for key in extra)))
        raise DomainError(f"{field}: {'; '.join(detail)}.")
    return value


def _list(value: Any, field: str, limit: int, *, nonempty: bool = False) -> list:
    if not isinstance(value, list) or len(value) > limit:
        raise DomainError(f"{field} muss eine Liste mit höchstens {limit} Einträgen sein.")
    if nonempty and not value:
        raise DomainError(f"{field} braucht mindestens einen Eintrag.")
    return value


def _references(value: Any, field: str) -> None:
    for reference in _list(value, field, 24):
        _text(reference, f"{field} entry", 2048)
        try:
            parsed = urlsplit(reference)
        except ValueError as exc:
            raise DomainError(f"{field} hat eine ungültige Referenzbild-URL.") from exc
        if (
            parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
            or not reference.startswith("/media/")
            or not re.fullmatch(r"/media/[A-Za-z0-9_./-]+", reference)
            or any(segment in (".", "..", "") for segment in reference[len("/media/"):].split("/"))
        ):
            raise DomainError("Referenzbilder müssen lokale /media/-Pfade ohne „..“, Query oder Fragment sein.")


def validate_assembly(assembly: Any) -> dict:
    """Validate an entire instruction package before any database mutation."""
    assembly = _object(assembly, "assembly", {
        "id", "title", "revision", "description", "instruction_status", "parts", "steps",
    }, {"assembled_reference_images"})
    _identifier(assembly["id"], "assembly.id")
    _text(assembly["title"], "assembly.title", 120)
    _text(assembly["revision"], "assembly.revision", 64)
    _text(assembly["description"], "assembly.description", 8000, empty=True)
    if assembly["instruction_status"] not in ("draft", "provided", "approved"):
        raise DomainError("assembly.instruction_status muss draft, provided oder approved sein.")
    _references(assembly.get("assembled_reference_images", []), "assembly.assembled_reference_images")

    parts = _list(assembly["parts"], "assembly.parts", 128, nonempty=True)
    part_ids: set[str] = set()
    for index, part in enumerate(parts):
        field = f"assembly.parts[{index}]"
        _object(part, field, {"id", "name", "quantity"}, {"visual_description", "reference_images", "vision_name"})
        part_id = _identifier(part["id"], f"{field}.id")
        if part_id in part_ids:
            raise DomainError(f"Doppelte Teile-ID: {part_id}.")
        part_ids.add(part_id)
        _text(part["name"], f"{field}.name", 160)
        # Optional English label for camera recognition; the vision model reports objects in English.
        _text(part.get("vision_name", ""), f"{field}.vision_name", 160, empty=True)
        _text(part.get("visual_description", ""), f"{field}.visual_description", 1500, empty=True)
        _references(part.get("reference_images", []), f"{field}.reference_images")
        if type(part["quantity"]) is not int or not 1 <= part["quantity"] <= 10000:
            raise DomainError(f"{field}.quantity muss eine ganze Zahl von 1 bis 10000 sein.")

    steps = _list(assembly["steps"], "assembly.steps", 128, nonempty=True)
    step_ids: set[str] = set()
    for index, step in enumerate(steps):
        field = f"assembly.steps[{index}]"
        _object(step, field, {
            "id", "title", "instruction", "part_ids", "completion_checks",
            "reference_images", "requires_configuration", "depends_on",
        }, {"visual_check"})
        step_id = _identifier(step["id"], f"{field}.id")
        if step_id in step_ids:
            raise DomainError(f"Doppelte Schritt-ID: {step_id}.")
        step_ids.add(step_id)
        dependencies = _list(step["depends_on"], f"{field}.depends_on", 128)
        seen_dependencies: set[str] = set()
        for dependency in dependencies:
            _identifier(dependency, f"{field}.depends_on entry")
            if dependency in seen_dependencies:
                raise DomainError(f"Schritt {step_id} nennt die Voraussetzung {dependency} doppelt.")
            seen_dependencies.add(dependency)
        _text(step["title"], f"{field}.title", 160)
        _text(step["instruction"], f"{field}.instruction", 8000)
        if type(step["requires_configuration"]) is not bool:
            raise DomainError(f"{field}.requires_configuration muss true oder false sein.")
        referenced_parts: set[str] = set()
        for part_id in _list(step["part_ids"], f"{field}.part_ids", 128):
            _identifier(part_id, f"{field}.part_ids entry")
            if part_id not in part_ids:
                raise DomainError(f"Schritt {step_id} verweist auf das unbekannte Teil {part_id}.")
            if part_id in referenced_parts:
                raise DomainError(f"Schritt {step_id} nennt das Teil {part_id} doppelt.")
            referenced_parts.add(part_id)
        check_ids: set[str] = set()
        checks = _list(step["completion_checks"], f"{field}.completion_checks", 64, nonempty=True)
        for check in checks:
            _object(check, f"{field}.completion_checks entry", {"id", "label", "verification"})
            check_id = _identifier(check["id"], f"{field}.completion_checks.id")
            if check_id in check_ids:
                raise DomainError(f"Schritt {step_id} hat die Prüfung {check_id} doppelt.")
            check_ids.add(check_id)
            _text(check["label"], f"{field}.completion_checks.label", 500)
            if check["verification"] not in ("operator", "visual", "tool"):
                raise DomainError(f"Schritt {step_id} hat eine ungültige Prüfart.")
        _references(step["reference_images"], f"{field}.reference_images")
        if "visual_check" in step:
            # A contrasting question the camera model can answer about the step's visible result.
            _object(step["visual_check"], f"{field}.visual_check", {"question", "not_done", "done"})
            for key in ("question", "not_done", "done"):
                _text(step["visual_check"][key], f"{field}.visual_check.{key}", 200)
            if step["visual_check"]["done"].strip().casefold() == step["visual_check"]["not_done"].strip().casefold():
                raise DomainError(f"visual_check von Schritt {step_id} braucht unterschiedliche Antworten für done und not_done.")

    dependencies_by_id = {step["id"]: step["depends_on"] for step in steps}
    for step in steps:
        for dependency in step["depends_on"]:
            if dependency not in step_ids:
                raise DomainError(f"Schritt {step['id']} hängt vom unbekannten Schritt {dependency} ab.")
    visited: set[str] = set()
    visiting: set[str] = set()

    def visit(step_id: str) -> None:
        if step_id in visiting:
            raise DomainError("Die Schrittabhängigkeiten dürfen keine Kreise enthalten.")
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency in dependencies_by_id[step_id]:
            visit(dependency)
        visiting.remove(step_id)
        visited.add(step_id)

    for step_id in step_ids:
        visit(step_id)

    encoded = _json(assembly)
    if len(encoded.encode("utf-8")) > 512_000:
        raise DomainError("Das Anleitungspaket ist größer als 512 KB.")
    return json.loads(encoded)


class Store:
    """A small SQLite repository with atomic, serialized workflow transitions."""

    def __init__(self, db_path: str | Path, seed_path: str | Path):
        self._lock = RLock()
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA busy_timeout = 5000")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS assembly_versions (
                id TEXT PRIMARY KEY,
                assembly_id TEXT NOT NULL,
                revision TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                assembly_version_id TEXT NOT NULL REFERENCES assembly_versions(id),
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                kind TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS events_session_id ON events(session_id, id);
            CREATE TABLE IF NOT EXISTS confirmations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                step_id TEXT NOT NULL,
                undone INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        with self._transaction():
            active = self._db.execute("SELECT value FROM metadata WHERE key = 'active_session'").fetchone()
            imported = self._db.execute("SELECT 1 FROM events WHERE kind = 'assembly_imported' LIMIT 1").fetchone()
            if active is None or not imported:
                try:
                    seed = validate_assembly(json.loads(Path(seed_path).read_text(encoding="utf-8")))
                except (OSError, ValueError) as exc:
                    if active is None:
                        raise DomainError(f"Das Anleitungspaket kann nicht geladen werden: {exc}") from exc
                    seed = None
                stored = self._read_state()["assembly"] if active else None
                if stored is None:
                    self._create_session(seed, "session_started", "Assembly session started.")
                # Until an operator imports a package, a revised seed file replaces the stored one.
                elif seed and (seed["id"], seed["revision"]) != (stored["id"], stored["revision"]):
                    self._create_session(seed, "seed_updated", f"Loaded instruction package revision {seed['revision']}; previous session retained.")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            else:
                self._db.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _create_session(self, assembly: dict, kind: str, message: str) -> None:
        version_id, session_id, timestamp = str(uuid4()), str(uuid4()), _now()
        first_step = next(step["id"] for step in assembly["steps"] if not step["depends_on"])
        self._db.execute(
            "INSERT INTO assembly_versions VALUES (?, ?, ?, ?, ?)",
            (version_id, assembly["id"], assembly["revision"], _json(assembly), timestamp),
        )
        payload = {
            "session": {
                "id": session_id, "assembly_id": assembly["id"], "status": "in_progress",
                "current_step_id": first_step,
                "started_at": timestamp, "updated_at": timestamp,
            },
            "progress": [
                {
                    "step_id": step["id"], "status": "active" if step["id"] == first_step else "pending",
                    "checks": {check["id"]: False for check in step["completion_checks"]},
                    "confirmed_by": None,
                }
                for index, step in enumerate(assembly["steps"])
            ],
            "observation": None,
        }
        self._db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)", (session_id, version_id, _json(payload), timestamp))
        self._db.execute(
            "INSERT INTO metadata(key, value) VALUES ('active_session', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (session_id,),
        )
        self._event(session_id, kind, message)

    def _read_state(self) -> dict:
        row = self._db.execute("""
            SELECT sessions.payload, assembly_versions.payload AS assembly
            FROM sessions JOIN assembly_versions ON sessions.assembly_version_id = assembly_versions.id
            WHERE sessions.id = (SELECT value FROM metadata WHERE key = 'active_session')
        """).fetchone()
        if row is None:
            raise DomainError("Es gibt keinen aktiven Montage-Durchgang.", 409)
        state = json.loads(row["payload"])
        state["assembly"] = json.loads(row["assembly"])
        events = self._db.execute(
            "SELECT id, kind, message, created_at FROM events WHERE session_id = ? ORDER BY id DESC LIMIT 100",
            (state["session"]["id"],),
        ).fetchall()
        state["events"] = [dict(event) for event in reversed(events)]
        state["available_step_ids"] = self._available(state)
        return state

    def _write_state(self, state: dict) -> None:
        state["session"]["updated_at"] = _now()
        payload = {key: state[key] for key in ("session", "progress", "observation")}
        self._db.execute("UPDATE sessions SET payload = ? WHERE id = ?", (_json(payload), state["session"]["id"]))

    def _event(self, session_id: str, kind: str, message: str) -> None:
        self._db.execute(
            "INSERT INTO events(session_id, kind, message, created_at) VALUES (?, ?, ?, ?)",
            (session_id, kind, message, _now()),
        )

    def get_state(self) -> dict:
        # A transaction gives a consistent snapshot even with another Store process.
        with self._transaction():
            return self._read_state()

    @staticmethod
    def _available(state: dict) -> list[str]:
        verified = {progress["step_id"] for progress in state["progress"] if progress["status"] == "verified"}
        return [
            step["id"] for step in state["assembly"]["steps"]
            if step["id"] not in verified and set(step["depends_on"]).issubset(verified)
        ]

    @staticmethod
    def _focus(state: dict, step_id: str | None) -> None:
        for progress in state["progress"]:
            if progress["status"] != "verified":
                progress["status"] = "active" if progress["step_id"] == step_id else "pending"
        state["session"]["current_step_id"] = step_id
        state["session"]["status"] = "complete" if step_id is None else "in_progress"
        state["observation"] = None

    def select_step(self, step_id: str) -> dict:
        with self._transaction():
            state = self._read_state()
            if step_id not in {step["id"] for step in state["assembly"]["steps"]}:
                raise DomainError("Unbekannter Montageschritt.", 404)
            if step_id not in state["available_step_ids"]:
                raise DomainError("Dieser Schritt ist fertig oder seine Voraussetzungen sind noch nicht bestätigt.", 409)
            if state["session"]["current_step_id"] == step_id:
                return state
            self._focus(state, step_id)
            self._write_state(state)
            title = next(step["title"] for step in state["assembly"]["steps"] if step["id"] == step_id)
            self._event(state["session"]["id"], "step_selected", f"Selected: {title}.")
            return self._read_state()

    @staticmethod
    def _active(state: dict, step_id: str) -> tuple[int, dict, dict]:
        if step_id not in {step["id"] for step in state["assembly"]["steps"]}:
            raise DomainError("Unbekannter Montageschritt.", 404)
        if state["session"]["current_step_id"] != step_id:
            raise DomainError("Nur der aktuelle Montageschritt kann geändert werden.", 409)
        for index, progress in enumerate(state["progress"]):
            if progress["step_id"] == step_id:
                return index, state["assembly"]["steps"][index], progress
        raise DomainError("Der aktuelle Montageschritt ist nicht verfügbar.", 409)

    def update_checks(self, step_id: str, checks: dict[str, bool]) -> dict:
        with self._transaction():
            state = self._read_state()
            _, _, progress = self._active(state, step_id)
            if not isinstance(checks, dict):
                raise DomainError("Die Prüfungen müssen ein Objekt sein.")
            for key, value in checks.items():
                if key not in progress["checks"]:
                    raise DomainError(f"Unbekannte Prüfung: {key}.")
                if type(value) is not bool:
                    raise DomainError("Prüfungswerte müssen true oder false sein.")
            progress["checks"].update(checks)
            self._write_state(state)
            return self._read_state()

    def confirm_step(self, step_id: str) -> dict:
        with self._transaction():
            state = self._read_state()
            _, step, progress = self._active(state, step_id)
            if step["requires_configuration"]:
                raise DomainError("Dieser Entwurfsschritt braucht eine echte Anleitung und Abnahmekriterien, bevor er bestätigt werden kann.", 409)
            if not all(progress["checks"].values()):
                raise DomainError("Hake jede Prüfung ab, bevor du diesen Schritt bestätigst.", 409)
            progress["status"] = "verified"
            progress["confirmed_by"] = "operator"
            available = self._available(state)
            self._focus(state, available[0] if available else None)
            self._write_state(state)
            self._db.execute("INSERT INTO confirmations(session_id, step_id) VALUES (?, ?)", (state["session"]["id"], step_id))
            self._event(state["session"]["id"], "step_completed", f"Operator confirmed: {step['title']}.")
            return self._read_state()

    def undo(self) -> dict:
        with self._transaction():
            state = self._read_state()
            confirmation = self._db.execute(
                "SELECT step_id FROM confirmations WHERE session_id = ? AND undone = 0 ORDER BY id DESC LIMIT 1",
                (state["session"]["id"],),
            ).fetchone()
            if confirmation is None:
                raise DomainError("Es gibt keinen fertigen Schritt zum Wiederöffnen.", 409)
            step_id = confirmation["step_id"]
            affected = {step_id}
            while True:
                descendants = {
                    step["id"] for step in state["assembly"]["steps"]
                    if set(step["depends_on"]) & affected
                }
                if descendants.issubset(affected):
                    break
                affected.update(descendants)
            for progress in state["progress"]:
                if progress["step_id"] in affected:
                    progress["status"] = "pending"
                    progress["checks"] = dict.fromkeys(progress["checks"], False)
                    progress["confirmed_by"] = None
            self._focus(state, step_id)
            self._db.executemany(
                "UPDATE confirmations SET undone = 1 WHERE session_id = ? AND step_id = ?",
                [(state["session"]["id"], affected_id) for affected_id in affected],
            )
            self._write_state(state)
            title = next(step["title"] for step in state["assembly"]["steps"] if step["id"] == step_id)
            self._event(state["session"]["id"], "step_reopened", f"Reopened: {title}.")
            return self._read_state()

    def restart(self) -> dict:
        with self._transaction():
            state = self._read_state()
            self._create_session(state["assembly"], "session_restarted", "Started a fresh session; previous session retained.")
            return self._read_state()

    def save_assembly(self, assembly: dict) -> dict:
        validated = validate_assembly(assembly)
        with self._transaction():
            self._create_session(validated, "assembly_imported", "Imported instruction package and started a fresh session.")
            return self._read_state()

    @staticmethod
    def _is_mismatch(observation: dict | None) -> bool:
        if not observation:
            return False
        return (
            observation.get("status") in ("mismatch", "incorrect", "warning")
            or observation.get("assessment") in ("mismatch", "incorrect", "warning")
            or bool(observation.get("issues"))
        )

    def record_observation(self, observation: dict) -> dict:
        if not isinstance(observation, dict):
            raise DomainError("Eine Beobachtung muss ein Objekt sein.")
        encoded = _json(observation)
        if len(encoded.encode("utf-8")) > 64_000:
            raise DomainError("Die Beobachtung ist größer als 64 KB.")
        observation = json.loads(encoded)
        with self._transaction():
            state = self._read_state()
            current_step = state["session"]["current_step_id"]
            if current_step is None:
                raise DomainError("Dieser Montage-Durchgang ist fertig.", 409)
            if observation.get("step_id", current_step) != current_step:
                raise DomainError("Die Beobachtung gehört zu einem Schritt, der nicht mehr aktiv ist.", 409)
            if observation.get("session_id", state["session"]["id"]) != state["session"]["id"]:
                raise DomainError("Die Beobachtung gehört zu einem Durchgang, der nicht mehr aktiv ist.", 409)
            observation["step_id"] = current_step
            observation.setdefault("created_at", _now())
            if self._is_mismatch(observation) and not self._is_mismatch(state["observation"]):
                summary = observation.get("summary")
                message = summary[:1000] if isinstance(summary, str) and summary.strip() else "Visual observation suggests a mismatch. Operator review is required."
                self._event(state["session"]["id"], "visual_mismatch", message)
            state["observation"] = observation
            self._write_state(state)
            return self._read_state()

    def append_event(self, kind: str, message: str) -> None:
        _identifier(kind, "Event kind")
        _text(message, "Event message", 4000)
        with self._transaction():
            state = self._read_state()
            self._event(state["session"]["id"], kind, message)
