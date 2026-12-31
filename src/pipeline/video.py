import subprocess
from pathlib import Path
from .models import Scene

class DiffusersVideoProvider:
    """Open-weight diffusers video. Lazy import; weights download on first use.
    Primary: Wan-AI/Wan2.2-TI2V-5B-Diffusers (Apache-2.0, 720p, consumer GPU).
    Optional high-end: Wan2.2 T2V-A14B. Lightweight: Lightricks/LTX-Video.
    Wan 2.5 is NOT used: hosted paid API only, no published weights."""
    def __init__(self, model_id: str): self.model_id, self._pipe = model_id, None
    def generate(self, scene: Scene, out: Path) -> Path:
        if self._pipe is None:
            import torch
            from diffusers import DiffusionPipeline
            self._pipe = DiffusionPipeline.from_pretrained(
                self.model_id, torch_dtype=torch.bfloat16)
            self._pipe.to("cuda" if torch.cuda.is_available() else "cpu")
        result = self._pipe(prompt=scene.visual_prompt,
                            num_frames=int(scene.duration_seconds * 24))
        frames = result.frames[0]
        from diffusers.utils import export_to_video
        out.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(out), fps=24)
        return out

class FFmpegMotionProvider:
    """No-GPU fallback: animated title card per scene. Always works offline."""
    def generate(self, scene: Scene, out: Path) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        title = scene.title.replace("'", "").replace(":", " -")
        vf = (f"drawtext=text='{title}':fontcolor=white:fontsize=64:"
              "x=(w-text_w)/2:y=(h-text_h)/2,zoompan=z='min(zoom+0.0015,1.15)':d=144:s=720x1280")
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi",
                        "-i", f"color=c=0x101828:s=720x1280:d={scene.duration_seconds}:r=24",
                        "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
                       check=True, capture_output=True)
        return out

def video_provider(settings):
    return {
        "wan22": lambda: DiffusersVideoProvider("Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
        "wan22-a14b": lambda: DiffusersVideoProvider("Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
        "ltx": lambda: DiffusersVideoProvider("Lightricks/LTX-Video"),
        "ffmpeg": FFmpegMotionProvider,
    }.get(settings.video_provider, FFmpegMotionProvider)()
