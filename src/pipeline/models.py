from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class Scene:
    title: str
    narration: str
    visual_prompt: str
    duration_seconds: float = 6.0
    clip_path: Path | None = None
    audio_path: Path | None = None

@dataclass
class Storyboard:
    topic: str
    hook: str
    scenes: list[Scene] = field(default_factory=list)
