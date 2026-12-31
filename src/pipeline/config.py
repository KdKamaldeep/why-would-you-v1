import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    script_provider: str = "template"      # template | gemini | ollama
    tts_provider: str = "kokoro"           # kokoro | piper
    video_provider: str = "wan22"          # wan22 | wan22-a14b | ltx | ffmpeg
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    kokoro_voice: str = "af_heart"
    kokoro_lang: str = "a"
    piper_model: str = ""
    wan_model: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    output_dir: Path = Path("outputs")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            script_provider=os.getenv("SCRIPT_PROVIDER", "template"),
            tts_provider=os.getenv("TTS_PROVIDER", "kokoro"),
            video_provider=os.getenv("VIDEO_PROVIDER", "wan22"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            kokoro_voice=os.getenv("KOKORO_VOICE", "af_heart"),
            kokoro_lang=os.getenv("KOKORO_LANG", "a"),
            piper_model=os.getenv("PIPER_MODEL", ""),
            wan_model=os.getenv("WAN_MODEL", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
            output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
        )
