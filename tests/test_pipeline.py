import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from pipeline.config import Settings
from pipeline.models import Scene
from pipeline.render import render_command
from pipeline.script import TemplateScriptProvider, script_provider
from pipeline.subtitles import srt_from_scenes
from pipeline.tts import KokoroTTS, PiperTTS, tts_provider
from pipeline.video import DiffusersVideoProvider, FFmpegMotionProvider, video_provider

def test_template_storyboard():
    b = TemplateScriptProvider().generate("Roman concrete")
    assert len(b.scenes) == 5 and b.hook and b.scenes[-1].title == "THE PAYOFF"

def test_provider_selection_no_paid():
    s = Settings()
    assert isinstance(tts_provider(s), KokoroTTS)
    assert isinstance(video_provider(s), DiffusersVideoProvider)
    assert video_provider(s).model_id == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert isinstance(tts_provider(Settings(tts_provider="piper")), PiperTTS)
    assert isinstance(video_provider(Settings(video_provider="ffmpeg")), FFmpegMotionProvider)
    assert isinstance(script_provider(Settings(script_provider="unknown")), TemplateScriptProvider)

def test_srt_covers_full_duration():
    srt = srt_from_scenes([Scene("TITLE", "Narration line", "prompt", 6.0)])
    assert "00:00:00,000 --> 00:00:06,000" in srt and "TITLE" in srt

def test_render_command_burns_subtitles():
    scene = Scene("T", "N", "p", clip_path=Path("a.mp4"))
    cmd = " ".join(render_command([scene], Path("s.srt"), Path("out.mp4")))
    assert "1080:1920" in cmd and "subtitles=s.srt" in cmd
