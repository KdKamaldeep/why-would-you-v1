import argparse, importlib.util, json, shutil
from dataclasses import asdict
from .config import Settings
from .render import render
from .script import script_provider
from .tts import tts_provider
from .video import video_provider

def health() -> dict:
    """No downloads. Reports optional deps and binaries only."""
    return {name: bool(importlib.util.find_spec(name))
            for name in ("kokoro", "diffusers", "torch", "faster_whisper")} | \
           {"ffmpeg": bool(shutil.which("ffmpeg")), "piper": bool(shutil.which("piper"))}

def main() -> None:
    p = argparse.ArgumentParser(prog="why-would-you")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    plan = sub.add_parser("plan"); plan.add_argument("topic")
    gen = sub.add_parser("generate"); gen.add_argument("topic")
    args = p.parse_args()
    settings = Settings.from_env()
    if args.cmd == "health":
        print(json.dumps(health(), indent=2)); return
    board = script_provider(settings).generate(args.topic)
    if args.cmd == "plan":
        print(json.dumps(asdict(board), indent=2, default=str)); return
    tts, video = tts_provider(settings), video_provider(settings)
    for i, scene in enumerate(board.scenes, 1):
        scene.audio_path = tts.synthesize(scene.narration,
                                          settings.output_dir / f"audio_{i}.wav")
        scene.clip_path = video.generate(scene, settings.output_dir / f"scene_{i}.mp4")
    print(render(board.scenes, settings.output_dir))

if __name__ == "__main__":
    main()
