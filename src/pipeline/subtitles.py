from pathlib import Path
from .models import Scene

def _ts(seconds: float) -> str:
    ms = int(seconds * 1000)
    return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"

def srt_from_scenes(scenes: list[Scene]) -> str:
    """Title + narration cue per scene, present for the full scene duration."""
    cues, start = [], 0.0
    for i, s in enumerate(scenes, 1):
        end = start + s.duration_seconds
        cues.append(f"{i}\n{_ts(start)} --> {_ts(end)}\n{s.title}\n{s.narration}\n")
        start = end
    return "\n".join(cues)

def transcribe(audio: Path, model_size: str = "small") -> str:
    """faster-whisper (MIT) word-timed SRT from narration audio. Lazy import."""
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="auto", compute_type="auto")
    segments, _ = model.transcribe(str(audio), word_timestamps=True)
    return "\n".join(f"{i}\n{_ts(s.start)} --> {_ts(s.end)}\n{s.text.strip()}\n"
                     for i, s in enumerate(segments, 1))
