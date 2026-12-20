"""Reviewed mounting memories learned from bounded, chronological camera examples."""

from __future__ import annotations

import asyncio
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
from typing import Literal
from uuid import uuid4

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from .domain import DomainError


def scope_key(assembly: dict) -> str:
    return hashlib.sha256(json.dumps(assembly, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compact_frame(frame: bytes) -> bytes:
    with Image.open(io.BytesIO(frame)) as image:
        image.thumbnail((640, 640))
        output = io.BytesIO()
        image.convert("RGB").save(output, format="JPEG", quality=85)
        return output.getvalue()


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def can_learn_mounting(step: dict) -> bool:
    return bool(not step["requires_configuration"] and 2 <= len(step["part_ids"]) <= 8
                and (step.get("visual_check") or any(check["verification"] == "visual" for check in step["completion_checks"])))


def grouped_component(item) -> bool:
    """A scene object may describe a whole connected assembly, rather than its pieces."""
    return bool(item.kind == "component" and item.location != "background"
                and re.search(r"\b(attached|assembled|connected|joined|assembly|structure)\b", item.looks_like, re.I))


class MountingRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=200)
    not_done: str = Field(min_length=1, max_length=200)
    done: str = Field(min_length=1, max_length=200)


class MountingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    learnable: StrictBool
    before: str = Field(max_length=400)
    action: str = Field(max_length=500)
    after: str = Field(max_length=400)
    moving_part_ids: list[str] = Field(max_length=8)
    target_part_ids: list[str] = Field(max_length=8)
    visible_cues: list[str] = Field(max_length=6)
    uncertainties: list[str] = Field(max_length=6)
    visual_check: MountingRule | None = None

    def validate_for_step(self, step: dict) -> None:
        moving, targets = set(self.moving_part_ids), set(self.target_part_ids)
        if (not self.learnable or not self.visual_check or not moving or not targets
                or moving & targets or moving | targets != set(step["part_ids"])
                or len(moving) != len(self.moving_part_ids) or len(targets) != len(self.target_part_ids)):
            raise DomainError("Die Erinnerung braucht eine sichtbare Montage-Änderung und die richtigen montierten und aufnehmenden Teile.", 422)
        texts = [self.before, self.action, self.after, *self.visible_cues,
                 self.visual_check.question, self.visual_check.not_done, self.visual_check.done]
        if not self.visible_cues or any(not text.strip() or len(text) > 500 for text in texts):
            raise DomainError("Beschreibe Ausgangszustand, Handlung, montiertes Ergebnis und sichtbare Merkmale.", 422)
        if any(not text.strip() or len(text) > 500 for text in self.uncertainties):
            raise DomainError("Unsicherheiten müssen kurze, nicht leere Beschreibungen sein.", 422)
        if self.visual_check.done.strip().casefold() == self.visual_check.not_done.strip().casefold():
            raise DomainError("Die Beschreibungen für montiert und nicht montiert müssen sich unterscheiden.", 422)


class MountingCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: str
    memory_id: str | None = None
    status: Literal["mounted", "unmounted", "held_or_in_motion", "not_visible"]
    joint_visible: StrictBool = False
    evidence: str = Field(default="", max_length=240)
    visible_part_ids: list[str] = Field(default_factory=list, max_length=8)


class MemoryJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["mounted", "unmounted", "held_or_in_motion", "not_visible"]
    joint_visible: StrictBool
    evidence: str = Field(max_length=240)
    visible_part_ids: list[str] = Field(default_factory=list, max_length=8)


class LearningStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS mounting_memories (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, assembly_id TEXT NOT NULL,
                step_id TEXT NOT NULL, source_session_id TEXT NOT NULL, live_session_id TEXT NOT NULL,
                status TEXT NOT NULL, lesson TEXT, model TEXT NOT NULL DEFAULT '',
                error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS mounting_memory_scope ON mounting_memories(scope, status, step_id);
            CREATE TABLE IF NOT EXISTS mounting_examples (
                memory_id TEXT NOT NULL REFERENCES mounting_memories(id) ON DELETE CASCADE,
                sequence INTEGER NOT NULL, captured_at TEXT NOT NULL, description TEXT NOT NULL,
                image BLOB NOT NULL, PRIMARY KEY(memory_id, sequence)
            );
            CREATE TABLE IF NOT EXISTS learning_preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)

    def close(self):
        with self.lock:
            self.db.close()

    def enabled(self, default=True):
        with self.lock:
            row = self.db.execute("SELECT value FROM learning_preferences WHERE key='enabled'").fetchone()
            return row[0] == "1" if row else default

    def set_enabled(self, enabled: bool):
        with self.lock:
            self.db.execute("INSERT INTO learning_preferences VALUES('enabled', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            ("1" if enabled else "0",))

    def _row(self, memory_id: str, assembly: dict | None = None):
        row = self.db.execute("SELECT * FROM mounting_memories WHERE id=?", (memory_id,)).fetchone()
        if not row:
            raise DomainError("Montage-Erinnerung nicht gefunden.", 404)
        if assembly is not None and row["scope"] != scope_key(assembly):
            raise DomainError("Diese Erinnerung gehört zu einem anderen Anleitungspaket.", 409)
        return row

    def _public(self, row):
        result = {key: row[key] for key in ("id", "step_id", "status", "model", "error", "created_at", "updated_at")}
        result["lesson"] = json.loads(row["lesson"]) if row["lesson"] else None
        frames = self.db.execute("SELECT sequence,captured_at,description FROM mounting_examples WHERE memory_id=? ORDER BY sequence", (row["id"],)).fetchall()
        result["frames"] = [{**dict(frame), "url": f"/api/learning/{row['id']}/frames/{frame['sequence']}"} for frame in frames]
        return result

    def list(self, assembly: dict):
        with self.lock:
            rows = self.db.execute("SELECT * FROM mounting_memories WHERE scope=? AND status!='superseded' ORDER BY created_at DESC LIMIT 64", (scope_key(assembly),)).fetchall()
            return [self._public(row) for row in rows]

    def get(self, memory_id: str, assembly: dict | None = None):
        with self.lock:
            return self._public(self._row(memory_id, assembly))

    def frames(self, memory_id: str):
        with self.lock:
            self._row(memory_id)
            return [dict(row) for row in self.db.execute("SELECT * FROM mounting_examples WHERE memory_id=? ORDER BY sequence", (memory_id,)).fetchall()]

    def frame(self, memory_id: str, sequence: int, assembly: dict):
        with self.lock:
            self._row(memory_id, assembly)
            row = self.db.execute("SELECT image FROM mounting_examples WHERE memory_id=? AND sequence=?", (memory_id, sequence)).fetchone()
            if not row:
                raise DomainError("Beispielbild nicht gefunden.", 404)
            return row[0]

    def propose(self, assembly: dict, step_id: str, source_session_id: str, live_session_id: str, frames: list[dict]):
        with self.lock:
            scope = scope_key(assembly)
            existing = self.db.execute("SELECT id FROM mounting_memories WHERE scope=? AND step_id=? AND source_session_id=? AND status IN ('analyzing','draft','failed')",
                                       (scope, step_id, source_session_id)).fetchone()
            if existing:
                return None
            memory_id, now = str(uuid4()), timestamp()
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute("INSERT INTO mounting_memories(id,scope,assembly_id,step_id,source_session_id,live_session_id,status,created_at,updated_at) VALUES(?,?,?,?,?,?,'analyzing',?,?)",
                                (memory_id, scope, assembly["id"], step_id, source_session_id, live_session_id, now, now))
                for frame in frames:
                    self.db.execute("INSERT INTO mounting_examples VALUES(?,?,?,?,?)",
                                    (memory_id, frame["sequence"], frame["captured_at"], frame["description"], frame["image"]))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            return memory_id

    def save_draft(self, memory_id: str, lesson: MountingDraft, model: str):
        with self.lock:
            cursor = self.db.execute("UPDATE mounting_memories SET status='draft',lesson=?,model=?,error=NULL,updated_at=? WHERE id=? AND status='analyzing'",
                                     (lesson.model_dump_json(), model, timestamp(), memory_id))
            if not cursor.rowcount:
                raise DomainError("Der Montage-Vorschlag wurde geändert oder verworfen.", 409)

    def failed(self, memory_id: str, error: str):
        with self.lock:
            self.db.execute("UPDATE mounting_memories SET status='failed',error=?,updated_at=? WHERE id=? AND status='analyzing'", (error[:300], timestamp(), memory_id))

    def retry(self, memory_id: str, assembly: dict):
        with self.lock:
            row = self._row(memory_id, assembly)
            if row["status"] == "active" or row["status"] == "superseded":
                raise DomainError("Eine gespeicherte Erinnerung kann nicht neu analysiert werden. Beobachte eine weitere Montage für einen neuen Vorschlag.", 409)
            self.db.execute("UPDATE mounting_memories SET status='analyzing',error=NULL,updated_at=? WHERE id=?", (timestamp(), memory_id))

    def confirm(self, memory_id: str, assembly: dict, lesson: MountingDraft | None = None):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                row = self._row(memory_id, assembly)
                if row["status"] != "draft":
                    raise DomainError("Warte auf einen Montage-Vorschlag, bevor du ihn bestätigst.", 409)
                draft = lesson or MountingDraft.model_validate_json(row["lesson"])
                step = next(step for step in assembly["steps"] if step["id"] == row["step_id"])
                draft.validate_for_step(step)
                self.db.execute("UPDATE mounting_memories SET status='superseded',updated_at=? WHERE scope=? AND step_id=? AND status='active'",
                                (timestamp(), row["scope"], row["step_id"]))
                self.db.execute("UPDATE mounting_memories SET status='active',lesson=?,updated_at=? WHERE id=?", (draft.model_dump_json(), timestamp(), memory_id))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            return self.get(memory_id, assembly)

    def delete(self, memory_id: str, assembly: dict):
        with self.lock:
            row = self._row(memory_id, assembly)
            step_id = row["step_id"]
            self.db.execute("DELETE FROM mounting_memories WHERE id=?", (memory_id,))
            return step_id

    def is_active(self, memory_id: str, assembly: dict):
        with self.lock:
            return bool(self.db.execute("SELECT 1 FROM mounting_memories WHERE id=? AND scope=? AND status='active'", (memory_id, scope_key(assembly))).fetchone())

    def active(self, assembly: dict, *, images=True):
        with self.lock:
            rows = self.db.execute("SELECT * FROM mounting_memories WHERE scope=? AND status='active'", (scope_key(assembly),)).fetchall()
            result = {}
            for row in rows:
                lesson = {"id": row["id"], "step_id": row["step_id"], "lesson": json.loads(row["lesson"])}
                if images:
                    frames = self.frames(row["id"])
                    lesson["before_image"], lesson["after_image"] = frames[0]["image"], frames[-1]["image"]
                result[row["step_id"]] = lesson
            return result


class MountingLearner:
    """Propose a memory after an observed transition; never activate its own output."""

    def __init__(self, store: LearningStore, models, enabled=True):
        self.store, self.models = store, models
        self.enabled = store.enabled(enabled)
        self.jobs = {}
        self.reset()

    def reset(self):
        self.context = None
        self.buffer = deque(maxlen=12)
        self.anchors, self.counts, self.attempted = {}, {}, set()

    @property
    def available(self):
        return bool(self.models.vlm_model and self.models.connection.mode == "local")

    def set_enabled(self, enabled: bool):
        self.enabled = enabled
        self.store.set_enabled(enabled)
        self.reset()

    def observe(self, assembly: dict, source_session_id: str, live_session_id: str, sequence: int, captured_at: datetime, frame: bytes, observation):
        if not self.enabled or not self.available:
            return
        context = (scope_key(assembly), source_session_id, live_session_id)
        if context != self.context:
            self.reset()
            self.context = context
        record = {"sequence": sequence, "captured_at": captured_at.isoformat(), "image": compact_frame(frame), "description": observation.description}
        self.buffer.append(record)
        checks = {check.step_id: check for check in observation.mounting_checks}
        for step in assembly["steps"]:
            step_id, parts = step["id"], set(step["part_ids"])
            if not can_learn_mounting(step):
                continue
            check = checks.get(step_id)
            before = ((check and check.status == "unmounted" and observation.view == "clear" and parts <= set(observation.visible_part_ids))
                      or bool(parts & set(observation.held_part_ids)))
            if before:
                self.anchors[step_id] = record
                self.counts[step_id] = 0
                self.attempted.discard(step_id)
                continue
            # A visual step without a handwritten rule can bootstrap from a
            # held-to-released sequence. The teacher and operator judge whether
            # it actually shows mounting; this observation never marks it done.
            identified = set(observation.visible_part_ids)
            components = sum(item.kind == "component" and item.location != "background" for item in observation.objects)
            grouped = any(grouped_component(item) for item in observation.objects)
            enough_context = (parts <= identified
                              or (len(parts & identified) >= max(1, len(parts)-1) and components >= 2)
                              or (bool(parts & identified) and grouped))
            uncertain_hold = any(item.is_held and item.part_id is None and item.kind in {"component", "unknown"}
                                 and item.location != "background" for item in observation.objects)
            ready = (observation.view == "clear" and enough_context
                     and not parts & set(observation.held_part_ids) and not uncertain_hold)
            mounted = ready and ((check and check.status == "mounted" and check.joint_visible)
                                 or check is None)
            self.counts[step_id] = self.counts.get(step_id, 0) + 1 if mounted else 0
            anchor = self.anchors.get(step_id)
            if self.counts[step_id] < 2 or not anchor or step_id in self.attempted or len(self.jobs) >= 2:
                continue
            self.attempted.add(step_id)
            if anchor["image"] == record["image"]:
                continue
            frames = [anchor, *[item for item in self.buffer if item["sequence"] > anchor["sequence"]]]
            indexes = sorted({0, len(frames)//3, 2*len(frames)//3, len(frames)-1})
            selected = [frames[index] for index in indexes]
            memory_id = self.store.propose(assembly, step_id, source_session_id, live_session_id, selected)
            if memory_id:
                self.schedule(memory_id, assembly)

    def schedule(self, memory_id: str, assembly: dict):
        if memory_id in self.jobs:
            raise DomainError("Diese Montage wird bereits analysiert.", 409)
        task = asyncio.create_task(self._build(memory_id, deepcopy(assembly)))
        self.jobs[memory_id] = task
        task.add_done_callback(lambda _task: self.jobs.pop(memory_id, None))

    async def _build(self, memory_id: str, assembly: dict):
        try:
            memory = self.store.get(memory_id, assembly)
            step = next(step for step in assembly["steps"] if step["id"] == memory["step_id"])
            draft = await self.models.learn_mounting(assembly, step, self.store.frames(memory_id))
            if draft.learnable:
                draft.validate_for_step(step)
            self.store.save_draft(memory_id, draft, self.models.learning_model)
        except asyncio.CancelledError:
            self.store.failed(memory_id, "Analysis interrupted. Retry this proposal when Monti is running.")
            raise
        except Exception as error:
            self.store.failed(memory_id, str(error))

    async def close(self):
        tasks = list(self.jobs.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
