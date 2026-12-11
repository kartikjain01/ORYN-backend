# ORYN Engine — Backend

Backend services powering [ORYN Engine](https://orynengine.com), an AI-powered audio toolkit for creators.

## Services

| Service | Path | Description |
|---------|------|-------------|
| **Voice Generation** | `/generate` | Text-to-speech with 13 AI voices (English & Hindi) via Kokoro TTS |
| **Voice Cloning** | `/clone` | Clone any voice in 17 languages using XTTS v2 |
| **Voice Editor** | `/edit` | AI audio enhancement — noise reduction, normalization, compression |

## Architecture

```
backend/
├── main.py                    # FastAPI root — mounts all services
├── voice_generation/
│   └── hf-deploy/             # Kokoro TTS (deployed on HF Space)
├── voice_clone/
│   └── hf-deploy/             # XTTS v2 voice cloning (deployed on HF Space)
├── voice_editor/
│   └── hf-deploy/             # Audio enhancement pipeline
└── requirements.txt
```

**Deployment:** The `hf-deploy/` folders contain the code running on [Hugging Face Spaces](https://huggingface.co/spaces/kartikjain12345/oryn-voice-gen). The frontend communicates with these via the Gradio client API.

## Supported Languages (Voice Cloning)

English, Spanish, French, German, Italian, Portuguese, Polish, Turkish, Russian, Dutch, Czech, Arabic, Chinese, Hungarian, Korean, Japanese, Hindi

## Tech Stack

- **Framework:** FastAPI + Uvicorn
- **TTS:** Kokoro ONNX, Coqui XTTS v2
- **Audio:** librosa, pydub, DeepFilterNet, pyloudnorm
- **ML:** PyTorch, Whisper, faster-whisper

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Requires Python 3.11 and a `.env` file with your API keys.

## License

Proprietary — © 2026 ORYN Engine
