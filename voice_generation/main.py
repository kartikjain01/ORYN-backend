import os
import sys
import re
import time
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from langdetect import detect, DetectorFactory

from text_intelligence.pipeline import TextIntelligencePipeline
from text_intelligence.speech_planner import build_speech_plan

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

DetectorFactory.seed = 0

# --- CONFIG ---
MODEL_FILE = "kokoro-v1.0.int8.onnx"
VOICE_FILE = "voices-v1.0.bin"
OUTPUT_FILE = "final_commercial_audio.wav"
SAMPLE_RATE = 24000
MAX_THREADS = 4
MAX_CHARS = 180

# --- VOICES ---
DEFAULT_VOICES = {
    "hi": "hm_omega",
    "en-us": "am_michael",
    "fallback": "am_michael"
}

# --- INIT ---
if not os.path.exists(MODEL_FILE):
    print("❌ Model files not found!")
    exit()

kokoro = Kokoro(MODEL_FILE, VOICE_FILE)
pipeline = TextIntelligencePipeline()


# --- CLEAN TEXT ---
def clean_text(text):
    text = text.replace("\ufeff", "")
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s*([.,!?।])\s*', r'\1 ', text)
    text = re.sub(r'[.,]{2,}', '.', text)
    text = re.sub(r'[!?]{2,}', '!', text)
    return text.strip()


# --- REMOVE PUNCTUATION FOR TTS ---
def tts_safe_text(text):
    text = re.sub(r'[.,!?।]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# --- WORD SAFE SPLIT ---
def split_long_sentence(sentence, max_chars):
    words = sentence.split()
    chunks = []
    current = ""

    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current += word + " "
        else:
            chunks.append(current.strip())
            current = word + " "

    if current:
        chunks.append(current.strip())

    return chunks


# --- SENTENCE SPLIT ---
def split_text_into_sentences(text, max_chars=MAX_CHARS):
    sentences = re.split(r'(?<=[.!?।])\s+', text.strip())

    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if len(sentence) > max_chars:
            chunks.extend(split_long_sentence(sentence, max_chars))
            continue

        if len(current) + len(sentence) <= max_chars:
            current += sentence + " "
        else:
            chunks.append(current.strip())
            current = sentence + " "

    if current:
        chunks.append(current.strip())

    return chunks


# --- LANGUAGE DETECTION ---
def detect_language_and_voice(text):
    if re.search(r'[\u0900-\u097F]', text):
        return DEFAULT_VOICES["hi"], "hi"
    return DEFAULT_VOICES["en-us"], "en-us"


# --- CROSSFADE ---
# FIX 2b: Use adaptive fade_samples so short chunks never fall through
def crossfade(a, b, fade_samples=400):
    # Safely reduce fade length to fit both chunks
    safe_fade = min(fade_samples, len(a) // 2, len(b) // 2)

    if safe_fade < 10:
        # Chunks too short to crossfade meaningfully — add tiny silence gap instead
        gap = np.zeros(int(SAMPLE_RATE * 0.04))
        return np.concatenate([a, gap, b])

    fade_out = np.linspace(1, 0, safe_fade)
    fade_in = np.linspace(0, 1, safe_fade)

    a_end = a[-safe_fade:] * fade_out
    b_start = b[:safe_fade] * fade_in

    return np.concatenate([
        a[:-safe_fade],
        a_end + b_start,
        b[safe_fade:]
    ])


# --- GENERATE AUDIO ---
def generate_chunk(task):
    index, text, speech_plan = task

    text = clean_text(text)

    if not text:
        return index, None

    # FIX 1: Guard against single-char or whitespace-only strings after cleaning
    text_stripped = tts_safe_text(text)
    if len(text_stripped) < 2:
        print(f"⚠️  Skipping chunk {index}: text too short after cleaning: {repr(text_stripped)}")
        return index, None

    print("\nDEBUG TEXT:", repr(text_stripped))

    voice, lang_code = detect_language_and_voice(text_stripped)
    print("DEBUG VOICE:", voice, "LANG:", lang_code)

    speed = speech_plan.get("speed", 1.0)

    try:
        samples, sr = kokoro.create(
            text_stripped,
            voice=voice,
            speed=speed,
            lang=lang_code
        )

        if samples is None or len(samples) == 0:
            print(f"⚠️  Kokoro returned empty audio for chunk {index}: {repr(text_stripped)}")
            return index, None

        samples = np.clip(samples, -1.0, 1.0)

        # FIX 1b: Add longer trailing silence for short inputs so they're audible
        word_count = len(text_stripped.split())
        silence_duration = 0.25 if word_count <= 2 else 0.1
        silence = np.zeros(int(sr * silence_duration))
        samples = np.concatenate([samples, silence])

        return index, samples

    except Exception as e:
        print(f"❌ Error in chunk {index}: {e}")
        return index, None


# --- MAIN ---
def main(custom_text=None, custom_output=None):

    if custom_text:
        input_text = clean_text(custom_text)

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        output_file = os.path.join(OUTPUT_DIR, custom_output)

    else:
        try:
            with open("script.txt", "r", encoding="utf-8") as f:
                input_text = clean_text(f.read())
            output_file = OUTPUT_FILE
        except FileNotFoundError:
            print("❌ script.txt not found!")
            return

    base_analysis = pipeline.run(input_text)
    cleaned = [s["original"] for s in base_analysis["preprocessing"]]
    processed_text = clean_text(" ".join(cleaned))

    sentences = split_text_into_sentences(processed_text)

    print(f"\n🧠 Processing {len(sentences)} sentences...\n")

    tasks = []

    for i, sentence in enumerate(sentences):
        nlp = pipeline.run(sentence)
        nlp["text"] = sentence

        speech_plan = build_speech_plan(nlp)
        tasks.append((i, sentence, speech_plan))

    start = time.time()

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        results = list(tqdm(executor.map(generate_chunk, tasks), total=len(tasks)))

    results.sort(key=lambda x: x[0])
    audio_chunks = [r[1] for r in results if r[1] is not None]

    if not audio_chunks:
        print("❌ Generation failed — no audio chunks produced")
        return

    print("\n🔗 Finalizing audio...")

    final = audio_chunks[0]

    for chunk in audio_chunks[1:]:
        final = crossfade(final, chunk)

    # FIX 3: Normalize ONCE cleanly — no over-amplification after normalize
    peak = np.max(np.abs(final))
    if peak > 0:
        final = final / peak * 0.90  # Normalize to 90% peak, no extra multiply

    final = np.clip(final, -0.95, 0.95)

    sf.write(output_file, final, SAMPLE_RATE)

    elapsed = time.time() - start
    print(f"✅ DONE in {elapsed:.1f}s")
    print(f"📁 Output: {output_file}")
    print("FULL PATH:", os.path.abspath(output_file))

    return output_file


if __name__ == "__main__":
    main()
