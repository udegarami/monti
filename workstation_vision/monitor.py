"""Live observation -> progress, check-ins and LLM decisions -> rate-limited speech events.

The monitor infers visual progress independently of operator-confirmed records; the operator can mark steps
the camera cannot verify. Full frame recording is optional; the separate learner persists selected proposal
examples. Structured events are persisted for future avatar clients.
"""

import asyncio
from collections import deque
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from threading import RLock
import time
from uuid import uuid4

from .domain import DomainError
from .live_types import CoachDecision, LiveObservation
from .providers import LocalModels, ProviderError, prerequisites, utc_now
from .settings import Settings


FIRST_CHECKIN_SECONDS = 20  # watching without verified progress before a check-in
CHECKIN_SECONDS = 60  # between check-ins while nothing changes


class LiveJournal:
    def __init__(self, path: Path):
        self.lock = RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS live_runs (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS live_events_session ON live_events(session_id, id);
        """)

    def save(self, state: dict, events: list[tuple[str, dict]]) -> None:
        with self.lock, self.db:
            for kind, payload in events:
                cursor = self.db.execute(
                    "INSERT INTO live_events(session_id,kind,payload,created_at) VALUES(?,?,?,?)",
                    (state["session_id"], kind, json.dumps(payload), utc_now()),
                )
                state["event_cursor"] = cursor.lastrowid
            self.db.execute(
                "INSERT INTO live_runs(id,payload,updated_at) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,updated_at=excluded.updated_at",
                (state["session_id"], json.dumps(state), utc_now()),
            )

    def events(self, session_id: str, after: int = 0, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM live_events WHERE session_id=? AND id>? ORDER BY id LIMIT ?",
                (session_id, after, min(limit, 200)),
            ).fetchall()
            return [{"id": row["id"], "type": row["kind"], "session_id": row["session_id"],
                     "created_at": row["created_at"], "data": json.loads(row["payload"])} for row in rows]


class LiveMonitor:
    def __init__(self, settings: Settings, models: LocalModels, learner=None):
        self.settings, self.models = settings, models
        self.learner = learner
        self.journal = LiveJournal(settings.db_path)
        self.generation = 0
        self.busy = False
        self.state = self._empty()
        self.assembly = None
        self.previous_frame = None
        self.history = deque(maxlen=4)
        self._reset_tracking()

    def _empty(self) -> dict:
        return {
            "schema_version": 1, "session_id": None, "source_session_id": None,
            "status": "idle", "description": "", "observation": None,
            "step": {"id": None, "title": None, "stability": "unknown"},
            "visible_step_ids": [], "marked_step_ids": [], "done_step_ids": [], "next_step_ids": [], "guide": None,
            "intervention": {"needed": False, "speak": False, "text": "", "reason": "none", "suppressed_reason": None},
            "latest_speech": None, "frame": None, "timings": None,
            "error": None, "decision_error": None, "event_cursor": 0, "updated_at": utc_now(),
            "models": {"vision": getattr(self.models, "vlm_model", self.settings.vlm_model),
                       "decision": getattr(self.models, "decision_model", self.settings.decision_model)},
        }

    def _reset_tracking(self):
        self.step_counts = {}
        self.undo_counts = {}
        self.visible = set()
        self.marked = set()
        self.new_steps = []
        self.candidate = None
        self.candidate_count = 0
        self.issue_key = None
        self.issue_count = 0
        self.occlusion_count = 0
        self.idle_since = None
        self.last_spoken_key = None
        self.last_spoken_at = float("-inf")
        self.last_progress_at = time.monotonic()
        self.last_checkin_at = float("-inf")
        self.clear_count = 0
        self.last_sequence = -1
        self.last_capture = None

    def snapshot(self) -> dict:
        return {**deepcopy(self.state), "processing": self.busy}

    def mounting_memory_changed(self, step_id: str):
        """Recheck camera evidence after a memory update; keep operator marks."""
        self.generation += 1
        self.state["intervention"] = self._empty()["intervention"]
        self.state["latest_speech"] = None
        if self.learner:
            self.learner.reset()
        if self.assembly is None:
            return
        affected = {step_id} | self._dependents(self._steps(), {step_id})
        self.visible -= affected
        for changed in affected:
            self.step_counts.pop(changed, None)
            self.undo_counts.pop(changed, None)
        self._update_progress()

    def start(self, assembly_state: dict) -> dict:
        if self.state["session_id"] and self.state["status"] not in ("idle", "stopped"):
            self.stop(self.state["session_id"])
        # Restarting the camera during the same procedure run keeps the progress seen or marked so far.
        same_run = (self.assembly is not None and self.state["source_session_id"] == assembly_state["session"]["id"]
                    and self.assembly["revision"] == assembly_state["assembly"]["revision"])
        kept = (self.visible, self.marked) if same_run else (set(), set())
        self.generation += 1
        self.state = self._empty()
        self.state.update(session_id=str(uuid4()), source_session_id=assembly_state["session"]["id"],
                          assembly_id=assembly_state["assembly"]["id"],
                          status="watching" if getattr(self.models, "vlm_model", self.settings.vlm_model) else "preview")
        self.assembly = deepcopy(assembly_state["assembly"])
        self.state["assembly_revision"] = self.assembly["revision"]
        self.previous_frame = None
        self.history.clear()
        self._reset_tracking()
        self.visible, self.marked = kept
        self._update_progress()
        self.journal.save(self.state, [("session.started", {"assembly_id": self.assembly["id"], "models": self.state["models"]})])
        return self.snapshot()

    def stop(self, session_id: str) -> dict:
        self._require_session(session_id)
        self.generation += 1
        self.state["status"] = "stopped"
        self.state["intervention"] = self._empty()["intervention"]
        self.state["updated_at"] = utc_now()
        self.previous_frame = None
        self.journal.save(self.state, [("session.stopped", {})])
        return self.snapshot()

    def _require_session(self, session_id: str):
        if session_id != self.state["session_id"]:
            raise DomainError("Diese Beobachtung ist nicht mehr aktiv.", 409)

    def _steps(self) -> dict[str, dict]:
        return {step["id"]: step for step in self.assembly["steps"] if not step["requires_configuration"]}

    def done(self) -> set[str]:
        return self.visible | self.marked

    def memory(self) -> dict:
        return {
            "step_id": self.state["step"]["id"], "visible_step_ids": sorted(self.done()),
            "next_step_ids": self.state["next_step_ids"], "recent": list(self.history),
            "last_speech": self.state["latest_speech"],
            "same_issue_observations": self.issue_count, "occluded_observations": self.occlusion_count,
            "idle_seconds": round(time.monotonic() - self.idle_since, 1) if self.idle_since else 0,
        }

    def mark_step(self, session_id: str, step_id: str, done: bool) -> dict:
        """The operator records a step the camera cannot verify (screws) or corrects a detection."""
        self._require_session(session_id)
        steps = self._steps()
        if step_id not in steps:
            raise DomainError("Unbekannter Schritt.", 404)
        if done:
            self.marked |= prerequisites(steps, [step_id]) & steps.keys()
            self.last_progress_at = time.monotonic()
        else:
            removed = {step_id} | self._dependents(steps, {step_id})
            self.marked -= removed
            self.visible -= removed
        self._update_progress()
        self.state["updated_at"] = utc_now()
        self.journal.save(self.state, [("step.marked", {"step_id": step_id, "done": done})])
        return self.snapshot()

    @staticmethod
    def _dependents(steps: dict[str, dict], step_ids: set[str]) -> set[str]:
        result = set(step_ids)
        while True:
            dependents = {step_id for step_id, step in steps.items() if set(step["depends_on"]) & result}
            if dependents <= result:
                return result - step_ids
            result |= dependents

    def _update_progress(self):
        steps, done = self._steps(), self.done()
        self.state["visible_step_ids"] = sorted(self.visible)
        self.state["marked_step_ids"] = sorted(self.marked)
        self.state["done_step_ids"] = sorted(done)
        self.state["next_step_ids"] = [step_id for step_id, step in steps.items()
                                       if step_id not in done and set(step["depends_on"]).issubset(done)]
        self.state["guide"] = self._guide()

    def _next_phrase(self) -> str:
        titles = [self._steps()[step_id]["title"] for step_id in self.state["next_step_ids"]]
        return " oder ".join(titles)

    def _guide(self) -> dict:
        """What Monti shows between interventions: where the assembly stands and what is left."""
        steps, done, upcoming = self._steps(), self.done(), set(self.state["next_step_ids"])
        learned = getattr(self.models, "learned_step_ids", lambda _assembly: set())(self.assembly)
        rows = [{"id": step_id, "title": step["title"],
                 "status": "done" if step_id in done else "next" if step_id in upcoming else "todo",
                 "source": "you" if step_id in self.marked else "camera" if step_id in self.visible else None,
                 "camera_checks": bool(step.get("visual_check") or step_id in learned), "learned_mounting": step_id in learned} for step_id, step in steps.items()]
        observation = self.state["observation"]
        if len(done) == len(steps):
            headline = "Alle Schritte sehen erledigt aus. Prüfe die Baugruppe noch einmal abschließend."
        elif not done and (observation is None or observation["view"] == "unrelated"):
            headline = "Ich warte auf die Teile. Leg sie so hin, dass die Kamera sie sieht."
        elif not done:
            headline = f"Ich habe noch keinen erledigten Schritt bestätigt. Als Nächstes prüfen: {self._next_phrase()}. Tippe auf Hilfe, wenn du mich brauchst."
        else:
            headline = f"{len(done)} von {len(steps)} Schritten erledigt. Als Nächstes: {self._next_phrase()}."
        return {"headline": headline, "steps": rows, "done_count": len(done), "total": len(steps)}

    def _track(self, observation: LiveObservation, now: float):
        valid = self._steps()
        candidate = observation.step_id if observation.evidence and observation.view == "clear" else None
        if candidate not in valid:
            candidate = None
        self.candidate_count = self.candidate_count + 1 if candidate and candidate == self.candidate else (1 if candidate else 0)
        self.candidate = candidate
        self.state["step"] = {"id": candidate, "title": valid[candidate]["title"] if candidate else None,
                              "stability": "stable" if self.candidate_count >= 2 else "tentative" if candidate else "unknown"}
        clear_evidence = observation.view == "clear" and bool(observation.evidence)
        observed = set(observation.visible_step_ids) & valid.keys() if clear_evidence else set()
        contradicted = set(observation.contradicted_step_ids) & valid.keys() if clear_evidence else set()
        before = set(self.visible)
        for step_id in valid:
            self.step_counts[step_id] = self.step_counts.get(step_id, 0) + 1 if step_id in observed and step_id not in contradicted else 0
            self.undo_counts[step_id] = self.undo_counts.get(step_id, 0) + 1 if step_id in contradicted else 0
            if self.step_counts[step_id] >= 2:
                self.visible.add(step_id)
        removed = {step_id for step_id, count in self.undo_counts.items() if count >= 2}
        removed |= self._dependents(valid, removed)
        self.visible -= removed
        self.new_steps = [step_id for step_id in valid if step_id in self.visible - before - self.marked]
        if self.new_steps:
            self.last_progress_at = now
        self._update_progress()
        issue = observation.issue if clear_evidence else None
        key = (issue.kind, issue.step_id) if issue and issue.step_id in valid else None
        self.issue_count = self.issue_count + 1 if key and key == self.issue_key else (1 if key else 0)
        self.issue_key = key
        self.occlusion_count = self.occlusion_count + 1 if observation.view == "occluded" else 0
        self.idle_since = (self.idle_since if self.idle_since is not None else now) if clear_evidence and candidate and observation.activity == "idle" else None
        self.clear_count = self.clear_count + 1 if clear_evidence and not issue else 0
        if self.clear_count >= 2 and observation.activity != "idle":
            self.last_spoken_key = None

    def _speech(self, text: str, reason: str, source_step_id: str | None) -> dict:
        created_at = datetime.now(timezone.utc)
        return {
            "schema_version": 1, "id": str(uuid4()), "session_id": self.state["session_id"],
            "text": text, "reason": reason, "source_step_id": source_step_id,
            "language": "de", "interrupt": False, "created_at": created_at.isoformat(),
            "expires_at": (created_at + timedelta(seconds=15)).isoformat(),
            "captured_at": self.state["frame"]["captured_at"] if self.state["frame"] else None,
        }

    def _decide(self, observation: LiveObservation, decision: CoachDecision, now: float) -> tuple[dict, dict | None]:
        result = {"needed": False, "speak": False, "text": "", "reason": decision.reason, "suppressed_reason": None}
        if not decision.intervene or not decision.utterance or decision.reason == "none":
            return result, None
        steps = {step["id"]: step for step in self.assembly["steps"]}
        source = steps.get(decision.source_step_id)
        eligible = False
        if decision.reason == "correction":
            eligible = bool(source and not source["requires_configuration"] and self.issue_count >= 2
                            and observation.issue and observation.issue.step_id == decision.source_step_id)
        elif decision.reason == "visibility":
            eligible = self.occlusion_count >= 3 and decision.source_step_id is None
        elif decision.reason == "guidance":
            eligible = bool(source and not source["requires_configuration"] and observation.view == "clear"
                            and self.idle_since is not None and now - self.idle_since >= 12
                            and decision.source_step_id in self.state["next_step_ids"])
        if not eligible:
            result["suppressed_reason"] = "insufficient_evidence"
            return result, None
        key = (decision.reason, decision.source_step_id, self.issue_key if decision.reason == "correction" else None)
        result.update(needed=True, text=decision.utterance)
        if key == self.last_spoken_key:
            result["suppressed_reason"] = "already_said"
            return result, None
        if now - self.last_spoken_at < self.settings.speech_cooldown:
            result["suppressed_reason"] = "cooldown"
            return result, None
        self.last_spoken_key, self.last_spoken_at = key, now
        result["speak"] = True
        return result, self._speech(decision.utterance, decision.reason, decision.source_step_id)

    def _checkin(self, observation: LiveObservation, now: float) -> tuple[dict, dict | None] | None:
        """Deterministic reactions: praise visible progress, and check in when nothing changes for a while."""
        steps, done = self._steps(), self.done()
        remaining = len(steps) - len(done)
        if self.new_steps:
            step = steps[self.new_steps[-1]]
            text = f"Gut, „{step['title']}“ sieht erledigt aus."
            text += f" Als Nächstes: {self._next_phrase()}." if remaining else " Das war der letzte Schritt."
            reason, source = "progress", step["id"]
        elif (remaining and observation.view != "unrelated" and observation.activity != "assembling"
              and now - self.last_progress_at >= (CHECKIN_SECONDS if done else FIRST_CHECKIN_SECONDS)
              and now - self.last_checkin_at >= CHECKIN_SECONDS):
            text = (f"Kommst du voran? Als Nächstes: {self._next_phrase()}. Tippe auf Hilfe, wenn du mich brauchst." if done else
                    f"Ich habe noch keinen erledigten Schritt bestätigt. Als Nächstes prüfen: {self._next_phrase()}. Tippe auf Hilfe, wenn du mich brauchst.")
            reason, source = "checkin", (self.state["next_step_ids"] or [None])[0]
            self.last_checkin_at = now
        else:
            return None
        result = {"needed": True, "speak": False, "text": text, "reason": reason, "suppressed_reason": None}
        if now - self.last_spoken_at < self.settings.speech_cooldown:
            result["suppressed_reason"] = "cooldown"
            return result, None
        self.last_spoken_at = now
        result["speak"] = True
        return result, self._speech(text, reason, source)

    def _record(self, session_id: str, sequence: int, frame: bytes, observation: LiveObservation):
        """Opt-in frame recording for tuning prompts on the real workbench."""
        folder = self.settings.db_path.parent / "recordings" / session_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{sequence:05d}.jpg").write_bytes(frame)
        (folder / f"{sequence:05d}.json").write_text(json.dumps(observation.model_dump(), indent=2) + "\n")

    async def process(self, session_id: str, sequence: int, captured_at: datetime, frame: bytes, source_session_id: str) -> dict:
        self._require_session(session_id)
        if self.state["status"] == "stopped":
            raise DomainError("Die Beobachtung ist gestoppt.", 409)
        if source_session_id != self.state["source_session_id"]:
            self.stop(session_id)
            raise DomainError("Anleitungspaket oder Durchgang haben sich geändert. Starte die Beobachtung neu.", 409)
        if not getattr(self.models, "vlm_model", self.settings.vlm_model):
            raise ProviderError("Für Live-Beschreibungen wird ein lokales Bildmodell gebraucht.")
        if self.busy:
            raise DomainError("Das vorige Bild wird noch verarbeitet. Sende danach ein neues.", 429)
        if sequence <= self.last_sequence or (self.last_capture and captured_at <= self.last_capture):
            raise DomainError("Doppeltes oder veraltetes Bild verworfen.", 409)
        self.busy = True
        generation = self.generation
        self.last_sequence, self.last_capture = sequence, captured_at
        started = time.monotonic()
        try:
            observation = await self.models.observe_live(self.assembly, self.memory(), frame, self.previous_frame)
            vision_done = time.monotonic()
            if generation != self.generation:
                raise DomainError("Die Beobachtung hat sich während der Bildanalyse geändert.", 409)
            if self.settings.record_frames:
                self._record(session_id, sequence, frame, observation)
            self.state["description"] = observation.description
            self.state["observation"] = observation.model_dump()
            self.state["frame"] = {"sequence": sequence, "captured_at": captured_at.isoformat()}
            self._track(observation, vision_done)
            if self.learner:
                self.learner.observe(self.assembly, source_session_id, session_id, sequence, captured_at, frame, observation)
            decision_error = None
            decision = CoachDecision()
            # The coach only has something to decide about a reported mistake or a view that stays blocked.
            if observation.issue or self.occlusion_count >= 3:
                try:
                    decision = await self.models.decide_live(self.assembly, observation, self.memory())
                except ProviderError as error:
                    decision_error = str(error)
            if generation != self.generation:
                raise DomainError("Die Beobachtung hat sich geändert, während der Coach entschied.", 409)
            finished = time.monotonic()
            self.state["decision_error"] = decision_error
            if (datetime.now(timezone.utc) - captured_at).total_seconds() > 20:
                intervention = {**self._empty()["intervention"], "suppressed_reason": "stale_frame"}
                speech = None
            else:
                intervention, speech = self._decide(observation, decision, finished)
                if not intervention["needed"]:
                    intervention, speech = self._checkin(observation, finished) or (intervention, speech)
            self.state.update(status="watching", error=None, intervention=intervention, updated_at=utc_now(),
                              timings={"vision_ms": round((vision_done-started)*1000), "decision_ms": round((finished-vision_done)*1000), "total_ms": round((finished-started)*1000)})
            if speech:
                self.state["latest_speech"] = speech
            self.history.append({"description": observation.description, "step_id": observation.step_id,
                                 "issue": observation.issue.model_dump() if observation.issue else None,
                                 "captured_at": captured_at.isoformat()})
            self.previous_frame = frame
            events = [("observation", {"description": observation.description, "step": self.state["step"],
                                        "visible_part_ids": observation.visible_part_ids, "assembly_state": observation.assembly_state,
                                        "mounting_checks": [check.model_dump() for check in observation.mounting_checks],
                                        "done_step_ids": self.state["done_step_ids"],
                                        "intervention": intervention, "timings": self.state["timings"],
                                        "captured_at": captured_at.isoformat()})]
            if speech:
                events.append(("speech", speech))
            self.journal.save(self.state, events)
            result = self.snapshot()
            result["processing"] = False
            return result
        except ProviderError as error:
            if generation == self.generation:
                self._track(LiveObservation(description="Observation unavailable"), time.monotonic())
                self.state.update(status="error", error=str(error), intervention=self._empty()["intervention"], updated_at=utc_now())
                self.previous_frame = None
                self.journal.save(self.state, [("pipeline.error", {"message": str(error)})])
            raise
        finally:
            self.busy = False
