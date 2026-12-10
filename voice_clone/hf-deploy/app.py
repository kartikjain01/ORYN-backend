import os
import sys
import uuid
import json
import re
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timezone

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.storage.paths import ensure_generation_dirs, ensure_voice_dirs
from backend.services.tts_engine.xtts_v2 import XTTSParams, synthesize
from backend.services.tts_engine.generate import generate_chunks, GenerateConfig
from backend.services.postprocess.merge import merge_chunks, MergeConfig
from backend.services.audio_preprocess.pipeline import (
    preprocess_stage1, preprocess_stage1_5, PreprocessConfig,
)
from backend.services.audio_preprocess.vad import vad_segment, VADConfig
from backend.services.audio_preprocess.quality import run_quality_checks, QualityConfig
from backend.services.voice_profile.builder import build_voice_profile

try:
    from backend.text_intelligence.pipeline import TextIntelligencePipeline
    text_pipeline = TextIntelligencePipeline()
except Exception:
    text_pipeline = None

try:
    from langdetect import detect as detect_lang
except Exception:
    detect_lang = None

try:
    from supabase import create_client
    _sb_url = os.getenv("SUPABASE_URL", "")
    _sb_key = os.getenv("SUPABASE_SERVICE_KEY", "")
    supabase = create_client(_sb_url, _sb_key) if _sb_url and _sb_key else None
except Exception:
    supabase = None


def upload_to_supabase(file_path, user_id, job_id):
    if not supabase:
        return None
    try:
        safe_user = user_id.strip().replace(" ", "_").replace(".", "").lower()
        file_name = f"voice-clone/{safe_user}_{job_id}.wav"
        with open(file_path, "rb") as f:
            supabase.storage.from_("outputs").upload(
                path=file_name, file=f,
                file_options={"content-type": "audio/wav", "x-upsert": "true"}
            )
        return supabase.storage.from_("outputs").get_public_url(file_name)
    except Exception as e:
        print(f"Upload error: {e}")
        return None


def _smart_chunk_text(text, max_len=250):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) <= max_len:
            current += " " + s
        else:
            chunks.append(current.strip())
            current = s
    if current:
        chunks.append(current.strip())
    return chunks


def create_voice(audio_path):
    if audio_path is None:
        return "", "No audio file uploaded"

    voice_id = f"voice_{uuid.uuid4().hex[:12]}"
    vp = ensure_voice_dirs(voice_id)

    raw_path = Path(vp.raw_dir) / "reference.wav"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(audio_path, str(raw_path))

    return voice_id, json.dumps({"success": True, "voice_id": voice_id, "raw_path": str(raw_path)})


def build_voice(voice_id):
    if not voice_id.strip():
        return "Provide a voice_id first"

    vp = ensure_voice_dirs(voice_id)
    raw_dir = Path(vp.raw_dir)
    candidates = sorted([p for p in raw_dir.glob("*") if p.is_file()])
    if not candidates:
        return json.dumps({"success": False, "error": "No raw audio found"})

    raw_in = candidates[0]
    cfg = PreprocessConfig(target_sr=24000)

    stage1_path = Path(vp.clean_dir) / "clean_stage1.wav"
    preprocess_stage1(str(raw_in), str(stage1_path), cfg)

    stage1_5_path = Path(vp.clean_dir) / "clean_stage1_5.wav"
    try:
        preprocess_stage1_5(str(stage1_path), str(stage1_5_path), cfg)
        vad_input = stage1_5_path
    except Exception:
        vad_input = stage1_path

    vad_out_dir = Path(vp.clean_dir)
    vad_result = vad_segment(str(vad_input), str(vad_out_dir), VADConfig(sr=24000))
    reference_clean = Path(vad_result["reference_clean"])

    report_path = Path(vp.clean_dir) / "intake_report.json"
    run_quality_checks(
        clean_stage1_wav=str(vad_input),
        segments_dir=str(Path(vp.clean_dir) / "segments"),
        reference_clean_wav=str(reference_clean),
        report_path=str(report_path),
        cfg=QualityConfig(),
    )

    profile = build_voice_profile(
        voice_id=voice_id,
        reference_wav_path=str(reference_clean),
        meta={"quality_report": str(report_path)},
    )

    profile_path = Path(vp.clean_dir) / "voice_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    return json.dumps({
        "success": True,
        "voice_id": voice_id,
        "reference_clean": str(reference_clean),
        "profile": str(profile_path),
    }, indent=2)


def generate_tts(voice_id, text, user_id, language):
    if not voice_id.strip():
        return None, "Provide a voice_id"
    if not text.strip():
        return None, "Provide text to generate"

    vp = ensure_voice_dirs(voice_id)
    ref = Path(vp.clean_dir) / "reference_clean.wav"
    if not ref.exists():
        prof_path = Path(vp.clean_dir) / "voice_profile.json"
        if prof_path.exists():
            try:
                d = json.loads(prof_path.read_text(encoding="utf-8"))
                rp = Path(d.get("ref_path", ""))
                if rp.exists():
                    ref = rp
            except Exception:
                pass
        if not ref.exists():
            return None, json.dumps({"success": False, "error": "Reference not found. Build voice first."})

    job_id = f"job_{uuid.uuid4().hex[:12]}"
    ensure_generation_dirs(job_id)

    XTTS_LANGS = {"en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hi", "hu", "ko"}
    lang_map = {"zh": "zh-cn"}
    lang = lang_map.get(language, language)
    if lang not in XTTS_LANGS:
        lang = "en"

    enhanced_text = text
    analysis = {}
    if text_pipeline and lang == "en":
        try:
            analysis = text_pipeline.run(text)
            enhanced_text = analysis.get("enhanced_text", text)
        except Exception:
            pass

    text_chunks = _smart_chunk_text(enhanced_text)
    all_chunk_paths = []

    from backend.storage.paths import ensure_generation_dirs as egd
    gp = egd(job_id)
    chunks_dir = Path(gp.root) / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    params = XTTSParams()

    for idx, chunk in enumerate(text_chunks):
        chunk_paths = generate_chunks(
            job_id=job_id,
            text=chunk,
            language=lang,
            speaker_wav_path=str(ref),
            params=params,
            cfg=GenerateConfig(),
        )
        for p in chunk_paths:
            p = Path(p)
            new_path = chunks_dir / f"{idx}_{p.name}"
            try:
                p.rename(new_path)
            except Exception:
                shutil.move(str(p), str(new_path))
            all_chunk_paths.append(str(new_path))

    final_path = Path(gp.root) / "final.wav"
    merge_chunks(
        chunk_wavs=all_chunk_paths,
        out_path=str(final_path),
        cfg=MergeConfig(crossfade_ms=35, loudnorm=True),
    )

    audio_url = upload_to_supabase(final_path, user_id, job_id)

    info = {
        "success": True,
        "job_id": job_id,
        "voice_id": voice_id,
        "language": lang,
        "audio_url": audio_url,
    }

    if not final_path.exists():
        return None, json.dumps({"success": False, "error": "Generation failed"})

    return str(final_path), json.dumps(info, indent=2)


with gr.Blocks(title="ORYN Voice Clone") as demo:
    gr.Markdown("# ORYN Voice Clone")
    gr.Markdown("XTTS v2 voice cloning with text intelligence pipeline.")

    with gr.Tab("1. Upload Voice"):
        with gr.Row():
            with gr.Column():
                vc_audio = gr.Audio(label="Reference Audio (clear speech, 10-30s)", type="filepath")
                vc_upload_btn = gr.Button("Upload Voice", variant="primary")
            with gr.Column():
                vc_voice_id = gr.Textbox(label="Voice ID (save this!)", interactive=False)
                vc_upload_info = gr.Textbox(label="Info", lines=3)
        vc_upload_btn.click(fn=create_voice, inputs=[vc_audio], outputs=[vc_voice_id, vc_upload_info])

    with gr.Tab("2. Build Voice"):
        with gr.Row():
            with gr.Column():
                bv_voice_id = gr.Textbox(label="Voice ID", placeholder="voice_xxxxxxxxxxxx")
                bv_btn = gr.Button("Build Voice Profile", variant="primary")
            with gr.Column():
                bv_info = gr.Textbox(label="Build Result", lines=8)
        bv_btn.click(fn=build_voice, inputs=[bv_voice_id], outputs=[bv_info])

    with gr.Tab("3. Generate Speech"):
        with gr.Row():
            with gr.Column():
                gen_voice_id = gr.Textbox(label="Voice ID", placeholder="voice_xxxxxxxxxxxx")
                gen_text = gr.Textbox(label="Text", lines=4, placeholder="Enter text to speak in cloned voice...")
                gen_lang = gr.Dropdown(choices=["en", "hi", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko"], value="en", label="Language")
                gen_user = gr.Textbox(label="User ID", value="demo_user", visible=False)
                gen_btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                gen_audio = gr.Audio(label="Generated Audio", type="filepath")
                gen_info = gr.Textbox(label="Info", lines=5)
        gen_btn.click(fn=generate_tts, inputs=[gen_voice_id, gen_text, gen_user, gen_lang], outputs=[gen_audio, gen_info])

demo.launch(server_name="0.0.0.0", server_port=7860)
