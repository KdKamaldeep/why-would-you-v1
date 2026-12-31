# WhyWouldYouFacts Video Pipeline v2

Clean redesign. **No paid APIs, nothing to buy.** Coqui XTTS and GPT-4 removed.

## Model decisions

| Stage | Primary | Fallback | Licence |
|---|---|---|---|
| Script | Template (offline) | Gemini free tier / local Ollama | — |
| TTS | **Kokoro-82M** | Piper local binary | Apache-2.0 / check voice licence |
| Video | **Wan2.2-TI2V-5B Diffusers** (720p, consumer GPU) | LTX-Video, FFmpeg motion | Apache-2.0 |
| Video high-end | Wan2.2 T2V-A14B optional | — | Apache-2.0 |
| Subtitles | faster-whisper + scene SRT | Scene titles/narration SRT | MIT |

### Why not Wan 2.5?
Wan 2.5 exists but is **not open source**: hosted paid API only, no published
weights, code or licence. Latest open Wan is **Wan2.2 (Apache-2.0)**.
Sources checked 1 Jan 2027:
- https://freakyjolly.com/wan-2-5-open-source-run-locally/
- https://www.genvidkit.com/blog/wan-2-5-open-source
- https://devplace.net/news/2ae78928ca1a-wan-2-2-is-still-the-last-open-weight-wan-you-can-run-locally-in-comfyui

Kokoro-82M code and weights are Apache-2.0; Piper is a local fallback
(verify each voice licence before commercial use).

## Architecture
```
src/pipeline/
  config.py     env settings, names only in .env.example
  models.py     Scene / Storyboard dataclasses
  script.py     template | gemini | ollama providers
  tts.py        kokoro | piper providers (lazy imports)
  video.py      wan22 | wan22-a14b | ltx | ffmpeg providers (lazy imports)
  subtitles.py  faster-whisper + full-duration scene SRT
  render.py     FFmpeg 1080x1920, burned-in titles/subtitles
  cli.py        health | plan | generate
tests/          mock/provider tests, no model downloads
```

## Run
```bash
pip install -e ".[dev]"          # core + tests, no heavy deps
python -m pipeline.cli health    # no downloads
PYTHONPATH=src python -m pipeline.cli plan "Roman concrete"
pip install -e ".[tts,video,subtitles]"   # only on GPU machine
VIDEO_PROVIDER=ffmpeg TTS_PROVIDER=piper PIPER_MODEL=voice.onnx \
  PYTHONPATH=src python -m pipeline.cli generate "Roman concrete"
```

## Migration from develop
See `docs/MIGRATION.md`. Legacy `src/core/coqui_voice_synthesizer.py`,
GPT-4 script generator and SVD paths are superseded by `src/pipeline/`.
