# Migration: develop -> redesign/open-source-pipeline-v2

- Coqui XTTS (broken) -> Kokoro-82M primary, Piper fallback.
- GPT-4 script -> template default, Gemini free / Ollama optional.
- WAN 2.1 -> Wan2.2-TI2V-5B Diffusers primary, T2V-A14B optional,
  LTX-Video lightweight, FFmpeg motion no-GPU fallback.
- Wan 2.5 rejected: hosted paid API, no open weights.
- Subtitles: faster-whisper; scene SRT guarantees titles/subtitles
  for the full duration even before transcription.
- Heavy deps are optional extras and lazy-imported; health check and
  tests download nothing.
- Secrets: env names only in .env.example; never commit .env.
