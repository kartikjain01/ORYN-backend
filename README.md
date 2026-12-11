# ORYN Engine — Backend

The AI backend for [ORYN Engine](https://orynengine.com). Three audio services
— voice generation, voice cloning and voice editing — running as a single
combined [Gradio](https://gradio.app) application on Hugging Face Spaces. The
frontend talks to it over the Gradio client API (`@gradio/client`).

This repository holds **both** the local development code (FastAPI, one service
per subfolder) and the production deployment (a combined `app.py` in
`voice_generation/hf-deploy/` that bundles all three services into one Space).

---

## What it does

### Voice Generation

Kokoro TTS — a lightweight ONNX model that runs on CPU. Fourteen voices ship in
the model (five English female, four English male, one English neutral, four
Hindi); thirteen are exposed to users (Nicole is withheld). Two model files are
downloaded from Hugging Face Hub on first boot:

- `kokoro-v1.0.onnx` — the ONNX inference graph
- `voices-v1.0.bin` — speaker embeddings

The voice list lives in `voice_generation/hf-deploy/voices.py`. Adding a voice
is one dict entry; the frontend picks it up from the `/list_voices` Gradio
endpoint.

### Voice Cloning

Coqui XTTS v2 — a multilingual autoregressive TTS model (~2 GB). Seventeen
languages: English, Spanish, French, German, Italian, Portuguese, Polish,
Turkish, Russian, Dutch, Czech, Arabic, Chinese (zh-cn), Hungarian, Korean,
Japanese, Hindi.

The clone flow has three stages, each its own Gradio tab and function:

1. **Upload Voice** — saves the reference audio under `data/voices/{voice_id}/`.
2. **Build Voice** — runs a preprocessing pipeline: noise removal
   (`preprocess_stage1`), optional secondary clean (`stage1_5`), VAD
   segmentation, quality checks, and finally builds a voice profile JSON.
3. **Generate Speech** — chunks the input text (max 250 chars per chunk),
   synthesises each chunk through XTTS, then crossfade-merges them into one
   file. English text goes through the Text Intelligence pipeline first
   (preprocessing → syntax → semantics → intent → emotion → prosody) for
   enhanced naturalness; other languages bypass it.

The XTTS model lazy-loads on first clone request and stays in memory.

### Voice Editor

A five-stage audio enhancement pipeline. Each stage can run independently or as
a "full enhance" pass:

| Stage | What it does |
|-------|-------------|
| **Noise Removal** | Three modes — basic (spectral gating), advanced (Wiener filter), deepfilter (DeepFilterNet neural model) |
| **Silence Trim** | Detects and removes leading/trailing silence and long pauses |
| **Echo Removal** | Reduces room reverb and echo artifacts |
| **Smart Compression** | Dynamic range compression tuned for voice |
| **Intelligent EQ** | Content-aware equalization for clarity |

A "YouTube Polish" flag chains all five with settings optimised for spoken
content on YouTube/podcasts.

---

## How it's deployed

The production app is a **single combined Gradio Space** at
[`kartikjain12345/oryn-voice-gen`](https://huggingface.co/spaces/kartikjain12345/oryn-voice-gen).
It lives in `voice_generation/hf-deploy/app.py` and bundles all three services
into tabbed Gradio UI.

The frontend never hits a REST API directly — it uses `@gradio/client` to call
the Gradio functions by name (e.g. `generate_tts`, `clone_generate`,
`editor_full_enhance`). Outputs are uploaded to Supabase storage
(`outputs` bucket) and the public URL is returned in the JSON response.

### Startup sequence

The combined `app.py` does several things before serving:

1. **Installs runtime deps** — `torchcodec`, `transformers`, `deepfilternet`,
   `torchaudio`, `numpy` are pip-installed at boot because the HF Space base
   image pins older versions.
2. **Patches DeepFilterNet** — rewrites `df/io.py` to use `soundfile` instead
   of removed `torchaudio` APIs; patches `get_device()` calls to force CPU.
3. **Patches NumPy** — adds missing `np.long` / `np.ulong` aliases for
   compatibility with older TTS code.
4. **Downloads Kokoro models** from Hub.
5. **Pre-loads DeepFilterNet and XTTS v2** so first requests don't timeout.

### Storage layout

```
Supabase "outputs" bucket:
  tts/{user}_{job}.wav           ← voice generation
  voice-clone/{user}_{job}.wav   ← voice clone
  editor/{user}_{filename}.wav   ← voice editor
```

---

## Project structure

```
backend/
├── main.py                        # FastAPI root — mounts /generate, /edit, /clone (AWS era)
├── requirements.txt               # Combined deps for local development
├── uploader.py                    # Supabase upload helper
├── utils/supabase_client.py
│
├── voice_generation/
│   ├── main.py, api.py            # Local FastAPI service
│   ├── voices.py                  # 14 Kokoro voice definitions
│   ├── text_intelligence/         # NLP pipeline (syntax, semantics, emotion, prosody)
│   │   ├── pipeline.py            # Orchestrator — runs all six analyzers in sequence
│   │   ├── preprocessing.py       # Text normalisation
│   │   ├── syntax.py              # POS tagging, dependency structure
│   │   ├── semantics.py           # Keyword/entity extraction
│   │   ├── intent.py              # Sentence intent classification
│   │   ├── emotion.py             # Emotion detection
│   │   └── prosody.py             # Stress, pacing, intonation markup
│   └── hf-deploy/
│       └── app.py                 # ⭐ THE DEPLOYED COMBINED SPACE — all 3 services
│
├── voice_clone/
│   ├── backend/
│   │   ├── services/
│   │   │   ├── audio_preprocess/  # Stage1, VAD, quality checks
│   │   │   ├── tts_engine/        # XTTS v2 wrapper (synthesize, generate_chunks)
│   │   │   ├── postprocess/       # Crossfade merge, loudness normalisation
│   │   │   └── voice_profile/     # Builds voice profile JSON from reference audio
│   │   ├── storage/paths.py       # Directory conventions for voices and generations
│   │   └── text_intelligence/     # Clone-side copy of the NLP pipeline
│   ├── data/                      # Local voice and generation data (gitignored)
│   └── hf-deploy/
│       └── app.py                 # Standalone clone Gradio app (not deployed separately)
│
└── voice_editor/
    ├── app/
    │   ├── services/              # enhancer, advanced_enhancer, deepfilter_enhancer,
    │   │                          # silence_trimmer, echo_remover, smart_compressor,
    │   │                          # intelligent_eq, pipeline
    │   ├── routes/                # FastAPI routes (local dev)
    │   └── utils/
    ├── hf-deploy/
    │   └── app.py                 # Standalone editor Gradio app (not deployed separately)
    └── tests/
```

`main.py` at the root is the **FastAPI mount** from the original AWS deployment.
It still works for local development (`uvicorn main:app`), but production runs
the combined Gradio `app.py` on HF Spaces instead.

---

## Tech stack

- **Runtime:** Python 3.11
- **Framework:** Gradio (production), FastAPI + Uvicorn (local dev)
- **TTS:** Kokoro ONNX 0.4.7, Coqui XTTS v2 (via `TTS==0.22.0`)
- **Audio:** librosa, pydub, soundfile, pyloudnorm, DeepFilterNet
- **ML:** PyTorch 2.1, Whisper, faster-whisper, transformers 4.36
- **Storage:** Supabase (auth + object storage)
- **Hosting:** Hugging Face Spaces (Gradio, free tier)

---

## Running locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**FastAPI (all three services):**

```bash
uvicorn main:app --reload --port 8000
```

**Combined Gradio app (matches production):**

```bash
cd voice_generation/hf-deploy
python app.py
# → http://localhost:7860
```

Requires Python 3.11. Create a `.env` in the repo root:

```bash
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your-service-role-key
```

The app works without Supabase — audio just won't persist to cloud storage.

---

## Environment

| Variable | Required | Purpose |
|----------|----------|---------|
| `SUPABASE_URL` | No | Supabase project URL |
| `SUPABASE_SERVICE_KEY` | No | Service-role key for storage uploads |
| `COQUI_TOS_AGREED` | Auto | Set to `1` at startup to skip Coqui TOS prompt |
| `FORCE_CPU` | Auto | Set to `1` — models run on CPU (HF free tier) |

---

## Known gaps

- **The combined Space `app.py` still has the old `en`/`hi` language fallback
  for voice clone** (line ~540) while the standalone `voice_clone/hf-deploy/app.py`
  has the 17-language fix. The HF Space was updated separately via git push.
- **`kokoro-v1.0.int8.onnx`** (88 MB) is tracked in plain git — should move to
  Git LFS.
- **Text Intelligence** only runs for English. Other languages get raw text
  passed directly to XTTS.
- **No rate limiting** on Gradio endpoints.
- **DeepFilterNet monkey-patch** at startup is fragile — a `deepfilternet`
  update could break the rewritten `io.py`.
- **Duplicate `text_intelligence/`** exists in both `voice_generation/` and
  `voice_clone/backend/` — same code, two copies.

---

## License

Proprietary — © 2026 ORYN Engine
