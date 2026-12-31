import subprocess, wave
from pathlib import Path

class KokoroTTS:
    """Primary TTS: Kokoro-82M, Apache-2.0, lightweight. Lazy import."""
    def __init__(self, voice="af_heart", lang="a"):
        self.voice, self.lang, self._pipe = voice, lang, None
    def synthesize(self, text: str, out: Path) -> Path:
        if self._pipe is None:
            from kokoro import KPipeline
            self._pipe = KPipeline(lang_code=self.lang)
        import numpy as np
        chunks = [audio for _, _, audio in self._pipe(text, voice=self.voice)]
        samples = (np.concatenate(chunks) * 32767).astype("<i2")
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes(samples.tobytes())
        return out

class PiperTTS:
    """Fallback TTS: Piper local binary + voice model. Check voice licence."""
    def __init__(self, model: str): self.model = model
    def synthesize(self, text: str, out: Path) -> Path:
        if not self.model:
            raise ValueError("Set PIPER_MODEL to a Piper .onnx voice path")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["piper", "--model", self.model, "--output_file", str(out)],
                       input=text.encode(), check=True)
        return out

def tts_provider(settings):
    return PiperTTS(settings.piper_model) if settings.tts_provider == "piper" \
        else KokoroTTS(settings.kokoro_voice, settings.kokoro_lang)
