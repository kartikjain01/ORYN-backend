import os
import json
import tempfile
import shutil
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from app.services.pipeline import process_audio_mode
from app.services.silence_trimmer import process_silence_trim
from app.services.echo_remover import process_echo_removal
from app.services.smart_compressor import process_smart_compression
from app.services.intelligent_eq import process_intelligent_eq

try:
    from supabase import create_client
    _sb_url = os.getenv("SUPABASE_URL", "")
    _sb_key = os.getenv("SUPABASE_SERVICE_KEY", "")
    supabase = create_client(_sb_url, _sb_key) if _sb_url and _sb_key else None
except Exception:
    supabase = None


def upload_to_supabase(file_path, user_id):
    if not supabase:
        return None
    try:
        safe_user = user_id.strip().replace(" ", "_").replace(".", "").lower()
        original_name = os.path.basename(file_path)
        file_name = f"editor/{safe_user}_{original_name}"
        with open(file_path, "rb") as f:
            supabase.storage.from_("outputs").upload(
                path=file_name, file=f,
                file_options={"content-type": "audio/wav", "x-upsert": "true"}
            )
        return supabase.storage.from_("outputs").get_public_url(file_name)
    except Exception as e:
        print(f"Upload error: {e}")
        return None


class FakeUploadFile:
    def __init__(self, filepath):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self._file = open(filepath, "rb")

    async def read(self):
        return self._file.read()

    def close(self):
        self._file.close()


async def full_enhance(audio_path, mode, youtube_polish, user_id):
    if audio_path is None:
        return None, "No audio file provided"

    os.makedirs("outputs", exist_ok=True)

    fake_file = FakeUploadFile(audio_path)
    try:
        result = await process_audio_mode(
            file=fake_file,
            mode=mode,
            youtube_polish=youtube_polish
        )
    finally:
        fake_file.close()

    output_path = result.get("output_path")
    if not output_path or not os.path.exists(output_path):
        return None, json.dumps({"success": False, "error": "Processing failed"})

    audio_url = upload_to_supabase(output_path, user_id) if user_id else None

    info = {
        "success": True,
        "mode": mode,
        "youtube_polish": str(youtube_polish),
        "supabase_url": audio_url,
        "steps": {
            "noise_removal": result.get("step_1_noise_removal", "done"),
            "silence_trim": str(result.get("step_2_silence_trim", "done")),
            "echo_removal": str(result.get("step_3_echo_removal", "done")),
            "compression": str(result.get("step_4_smart_compression", "done")),
            "eq": str(result.get("step_5_intelligent_eq", "done")),
        }
    }

    return output_path, json.dumps(info, indent=2, default=str)


def noise_removal_only(audio_path, mode):
    if audio_path is None:
        return None, "No audio file provided"

    with open(audio_path, "rb") as f:
        content = f.read()

    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    input_tmp.write(content)
    input_tmp.close()
    input_path = input_tmp.name

    output_path = input_path.replace(".wav", f"_{mode}_cleaned.wav")

    if mode == "basic":
        from app.services.enhancer import enhance_audio
        enhance_audio(input_path, output_path)
    elif mode == "advanced":
        from app.services.advanced_enhancer import enhance_audio_advanced
        enhance_audio_advanced(input_path, output_path)
    elif mode == "deepfilter":
        from app.services.deepfilter_enhancer import enhance_audio_deepfilter
        enhance_audio_deepfilter(input_path, output_path)

    if os.path.exists(output_path):
        return output_path, json.dumps({"success": True, "mode": mode})
    return None, json.dumps({"success": False, "error": "Processing failed"})


def silence_trim(audio_path):
    if audio_path is None:
        return None, "No audio file provided"

    with open(audio_path, "rb") as f:
        content = f.read()

    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    input_tmp.write(content)
    input_tmp.close()
    input_path = input_tmp.name
    output_path = input_path.replace(".wav", "_trimmed.wav")

    result = process_silence_trim(input_path, output_path)

    if os.path.exists(output_path):
        return output_path, json.dumps({"success": True, "result": str(result)})
    return None, json.dumps({"success": False})


def echo_remove(audio_path):
    if audio_path is None:
        return None, "No audio file provided"

    with open(audio_path, "rb") as f:
        content = f.read()

    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    input_tmp.write(content)
    input_tmp.close()
    input_path = input_tmp.name
    output_path = input_path.replace(".wav", "_echo_clean.wav")

    result = process_echo_removal(input_path, output_path)

    if os.path.exists(output_path):
        return output_path, json.dumps({"success": True, "result": str(result)})
    return None, json.dumps({"success": False})


def compress_audio(audio_path):
    if audio_path is None:
        return None, "No audio file provided"

    with open(audio_path, "rb") as f:
        content = f.read()

    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    input_tmp.write(content)
    input_tmp.close()
    input_path = input_tmp.name
    output_path = input_path.replace(".wav", "_compressed.wav")

    result = process_smart_compression(input_path, output_path)

    if os.path.exists(output_path):
        return output_path, json.dumps({"success": True, "result": str(result)})
    return None, json.dumps({"success": False})


def eq_audio(audio_path):
    if audio_path is None:
        return None, "No audio file provided"

    with open(audio_path, "rb") as f:
        content = f.read()

    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    input_tmp.write(content)
    input_tmp.close()
    input_path = input_tmp.name
    output_path = input_path.replace(".wav", "_eq.wav")

    result = process_intelligent_eq(input_path, output_path)

    if os.path.exists(output_path):
        return output_path, json.dumps({"success": True, "result": str(result)})
    return None, json.dumps({"success": False})


with gr.Blocks(title="ORYN Voice Editor") as demo:
    gr.Markdown("# ORYN Voice Editor")
    gr.Markdown("AI audio enhancement pipeline — noise removal, silence trim, echo removal, compression, EQ.")

    with gr.Tab("Full Enhance"):
        with gr.Row():
            with gr.Column():
                fe_audio = gr.Audio(label="Upload Audio", type="filepath")
                fe_mode = gr.Dropdown(choices=["basic", "advanced", "deepfilter"], value="advanced", label="Mode")
                fe_polish = gr.Checkbox(label="YouTube Polish", value=True)
                fe_user = gr.Textbox(label="User ID", value="demo_user", visible=False)
                fe_btn = gr.Button("Enhance", variant="primary")
            with gr.Column():
                fe_out = gr.Audio(label="Enhanced Audio", type="filepath")
                fe_info = gr.Textbox(label="Info", lines=6)
        fe_btn.click(fn=full_enhance, inputs=[fe_audio, fe_mode, fe_polish, fe_user], outputs=[fe_out, fe_info])

    with gr.Tab("Noise Removal"):
        with gr.Row():
            with gr.Column():
                nr_audio = gr.Audio(label="Upload Audio", type="filepath")
                nr_mode = gr.Dropdown(choices=["basic", "advanced", "deepfilter"], value="deepfilter", label="Mode")
                nr_btn = gr.Button("Remove Noise", variant="primary")
            with gr.Column():
                nr_out = gr.Audio(label="Cleaned Audio", type="filepath")
                nr_info = gr.Textbox(label="Info", lines=3)
        nr_btn.click(fn=noise_removal_only, inputs=[nr_audio, nr_mode], outputs=[nr_out, nr_info])

    with gr.Tab("Silence Trim"):
        with gr.Row():
            with gr.Column():
                st_audio = gr.Audio(label="Upload Audio", type="filepath")
                st_btn = gr.Button("Trim Silence", variant="primary")
            with gr.Column():
                st_out = gr.Audio(label="Trimmed Audio", type="filepath")
                st_info = gr.Textbox(label="Info", lines=3)
        st_btn.click(fn=silence_trim, inputs=[st_audio], outputs=[st_out, st_info])

    with gr.Tab("Echo Removal"):
        with gr.Row():
            with gr.Column():
                er_audio = gr.Audio(label="Upload Audio", type="filepath")
                er_btn = gr.Button("Remove Echo", variant="primary")
            with gr.Column():
                er_out = gr.Audio(label="Echo-free Audio", type="filepath")
                er_info = gr.Textbox(label="Info", lines=3)
        er_btn.click(fn=echo_remove, inputs=[er_audio], outputs=[er_out, er_info])

    with gr.Tab("Compression"):
        with gr.Row():
            with gr.Column():
                co_audio = gr.Audio(label="Upload Audio", type="filepath")
                co_btn = gr.Button("Compress", variant="primary")
            with gr.Column():
                co_out = gr.Audio(label="Compressed Audio", type="filepath")
                co_info = gr.Textbox(label="Info", lines=3)
        co_btn.click(fn=compress_audio, inputs=[co_audio], outputs=[co_out, co_info])

    with gr.Tab("Intelligent EQ"):
        with gr.Row():
            with gr.Column():
                eq_audio_in = gr.Audio(label="Upload Audio", type="filepath")
                eq_btn = gr.Button("Apply EQ", variant="primary")
            with gr.Column():
                eq_out = gr.Audio(label="EQ Audio", type="filepath")
                eq_info = gr.Textbox(label="Info", lines=3)
        eq_btn.click(fn=eq_audio, inputs=[eq_audio_in], outputs=[eq_out, eq_info])

demo.launch(server_name="0.0.0.0", server_port=7860)
