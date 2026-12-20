"""Validated observations at the boundary between a VLM and Monti's policy."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator
from .learning import MountingCheck


def clip(text: str, limit: int) -> str:
    """Grammar-limited output stops mid-sentence; end at a sentence or word boundary instead."""
    text = " ".join(text.split())
    if len(text) < limit:
        return text
    cut = text[:limit - 1]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end > limit // 3:
        return cut[:end + 1]
    return cut.rsplit(" ", 1)[0].rstrip(",;:") + "…"


class ObservedIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["wrong_part", "wrong_slot", "orientation", "missing_connection", "other"]
    step_id: str
    evidence: str = Field(min_length=1, max_length=400)

    @field_validator("evidence")
    @classmethod
    def meaningful(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("An issue needs visible evidence")
        return text.strip()


class LiveObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1, max_length=280, description="One short sentence describing the current photo, not the catalogue or instructions.")
    view: Literal["clear", "occluded", "unrelated", "unknown"] = Field(default="unknown", description="clear if relevant objects can be seen; unrelated if no assembly parts are visible.")
    activity: Literal["assembling", "idle", "unknown"] = Field(default="unknown", description="idle for stationary parts; assembling only for visible manipulation, not merely because assembly parts exist.")
    visible_part_ids: list[str] = Field(default_factory=list, max_length=128, description="ONLY part IDs actually identifiable in the CURRENT photo. Never list the whole catalogue automatically. [] if none.")
    held_part_ids: list[str] = Field(default_factory=list, max_length=128)
    mounting_checks: list[MountingCheck] = Field(default_factory=list, max_length=128)
    objects: list["ObservedObject"] = Field(default_factory=list, max_length=32)
    hands: str = "unknown"
    hands_detail: str = ""
    assembly_state: Literal["unknown", "loose_parts", "partial", "assembled"] = Field(default="unknown", description="loose_parts for a single separate part or several disconnected parts; partial for connected subsets; assembled for the whole connected structure, without certifying screws or torque.")
    step_id: str | None = Field(default=None, description="Currently observed procedure step, or null if the action cannot be identified. Not the next requested step.")
    visible_step_ids: list[str] = Field(default_factory=list, max_length=32, description="Step IDs whose visible RESULT is present. A loose arm is not an installed arm; top screws do not prove base screws. [] when unverified.")
    contradicted_step_ids: list[str] = Field(default_factory=list, max_length=32, description="Clearly observed undo/removal only; not hidden parts or unfinished next steps. Usually [].")
    evidence: list[Annotated[str, Field(max_length=120)]] = Field(default_factory=list, max_length=4, description="Up to four short visible facts supporting the observation; never copy catalogue descriptions as if observed.")
    issue: ObservedIssue | None = Field(default=None, description="null unless a visible contradiction of a supplied instruction is present. Unfinished assembly or interchangeable screw colour is not an issue.")

    @field_validator("description", mode="before")
    @classmethod
    def meaningful(cls, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("The live description cannot be blank")
        return clip(text, 280)

    @field_validator("evidence", mode="before")
    @classmethod
    def clean_evidence(cls, values):
        if not isinstance(values, list) or not all(isinstance(text, str) for text in values):
            return values
        # Small models repeat the same fact; keep distinct ones.
        return list(dict.fromkeys(text for text in (clip(value, 120) for value in values) if text))[:4]


TAPE_COLOURS = ("green", "orange", "blue", "red", "yellow", "white", "purple", "pink")


class SceneObject(BaseModel):
    """One object as the VLM sees it, before Monti maps it to a part. No part names are shown to the model."""
    model_config = ConfigDict(extra="forbid")
    looks_like: str = Field(max_length=80, description="colour, shape and notable features such as holes, e.g. 'black bar with two holes'")
    tape: Literal[("none", *TAPE_COLOURS, "other")] = Field(description="colour of any tape or band on the object, none if it has none")
    held: bool = Field(description="true if this object is gripped, pinched, carried or supported in a hand; proximity alone is false")
    kind: Literal["component", "tool", "everyday_object", "person", "unknown"] = "unknown"
    location: Literal["workbench", "hand", "background", "unknown"] = "unknown"
    hand_contact: Literal["gripping", "supporting", "touching", "none", "uncertain"] = Field(
        default="uncertain", description="gripping includes pinching; supporting includes resting on a palm; touching is not holding")

    @property
    def is_held(self) -> bool:
        return self.hand_contact in {"gripping", "supporting"} or (self.hand_contact == "uncertain" and self.held)

    @field_validator("looks_like", mode="before")
    @classmethod
    def short(cls, text):
        return clip(text, 80) if isinstance(text, str) else text


class SceneReport(BaseModel):
    """Unprimed scene report. Small VLMs list catalogue parts that are not there when shown a catalogue."""
    model_config = ConfigDict(extra="forbid")
    description: str = Field(max_length=240, description="two short sentences about the objects on the work surface and what the hands do")
    objects: list[SceneObject] = Field(default_factory=list, max_length=32)
    # Describing the hands first keeps an open hand next to a part from being classified as holding it.
    hands_detail: str = Field(max_length=100, description="what each visible hand is doing")
    hands: Literal["no_hands", "open_or_resting", "gripping_object", "supporting_object", "uncertain"]
    view: Literal["clear", "blocked", "empty"] = Field(description="blocked if hands or things hide the objects, empty if there are no objects")

    @field_validator("description", "hands_detail", mode="before")
    @classmethod
    def tidy(cls, text, info):
        return clip(text, 240 if info.field_name == "description" else 100) if isinstance(text, str) else text


class ObservedObject(SceneObject):
    part_id: str | None = None


LiveObservation.model_rebuild()


class CoachDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intervene: StrictBool = False
    reason: Literal["none", "correction", "guidance", "visibility"] = "none"
    utterance: str = Field(default="", max_length=280)
    source_step_id: str | None = None

    @field_validator("utterance")
    @classmethod
    def trim(cls, text: str) -> str:
        return text.strip()

    @model_validator(mode="after")
    def consistent_silence(self):
        if not self.intervene or self.reason == "none" or not self.utterance:
            self.intervene = False
            self.reason = "none"
            self.utterance = ""
            self.source_step_id = None
        return self
