import subprocess
from pathlib import Path
from .models import Scene
from .subtitles import srt_from_scenes

def render_command(scenes: list[Scene], srt: Path, out: Path) -> list[str]:
    inputs, filters = [], []
    for i, s in enumerate(scenes):
        inputs += ["-i", str(s.clip_path)]
    audio_offset = len(scenes)
    for s in scenes:
        if s.audio_path:
            inputs += ["-i", str(s.audio_path)]
    for i, s in enumerate(scenes):
        filters.append(f"[{i}:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                       f"crop=1080:1920,setsar=1,fps=30,trim=duration={s.duration_seconds},setpts=PTS-STARTPTS[v{i}]")
    concat = "".join(f"[v{i}]" for i in range(len(scenes))) + \
        f"concat=n={len(scenes)}:v=1:a=0,subtitles={srt}:force_style=" \
        "'FontName=DejaVu Sans,FontSize=16,Bold=1,PrimaryColour=&HFFFFFF,Outline=2,Shadow=1,Alignment=2,MarginV=110'[vout]"
    filters.append(concat)
    cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters),
           "-map", "[vout]"]
    if any(s.audio_path for s in scenes):
        audio_inputs = "".join(f"[{audio_offset+i}:a]" for i in range(len(scenes)))
        filters[-1] = concat  # keep video chain; audio concat appended below
        cmd[cmd.index("-filter_complex") + 1] = ";".join(
            filters + [f"{audio_inputs}concat=n={len(scenes)}:v=0:a=1[aout]"])
        cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "160k", "-shortest"]
    return cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
                  "-movflags", "+faststart", str(out)]

def render(scenes: list[Scene], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    srt = out_dir / "subtitles.srt"
    srt.write_text(srt_from_scenes(scenes))
    out = out_dir / "final_reel.mp4"
    subprocess.run(render_command(scenes, srt, out), check=True, capture_output=True)
    return out
