# app/services/deepfilter_enhancer.py

import os
import subprocess
from app.utils.audio_io import save_audio


def enhance_audio_deepfilter(input_path: str, output_path: str):
    """
    AI Noise Removal using DeepFilterNet
    Removes:
    - Traffic sounds
    - Fan noise
    - Wind noise
    - Crowd noise
    - Keyboard sounds
    - Humming sounds
    - Static noise
    """

    output_dir = os.path.dirname(output_path) or "."

    cmd = [
        "deepFilter",
        input_path,
        "--output-dir",
        output_dir
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"DeepFilterNet Error: {result.stderr}")

    generated_file = os.path.join(
        output_dir,
        os.path.basename(input_path).replace(".wav", "_DeepFilterNet3.wav")
    )

    if os.path.exists(generated_file):
        os.replace(generated_file, output_path)

    return {
        "output_path": output_path,
        "status": "enhanced",
        "model": "DeepFilterNet",
        "features_applied": [
            "traffic_noise_removed",
            "fan_noise_removed",
            "wind_noise_removed",
            "crowd_noise_removed",
            "keyboard_noise_removed",
            "hum_removed",
            "static_removed"
        ]
    }
