import re

from .preprocessing import clean_text
from .emotion import detect_emotion


class TextIntelligencePipeline:

    def run(self, text: str):

        # 🔥 normalize input
        text = re.sub(r'\s+', ' ', text.strip())

        # 1. Clean text
        cleaned = clean_text(text)

        # 2. Sentence splitting
        raw_sentences = re.split(r'(?<=[.!?।])\s+', cleaned)

        # 3. Emotion detection
        emotion = detect_emotion(cleaned)

        # 4. Clean sentences
        valid_sentences = []

        for s in raw_sentences:
            s = s.strip()
            if not s:
                continue

            # 🔥 ensure proper ending
            if not re.search(r'[.!?।]$', s):
                s += '.'

            valid_sentences.append(s)

        enhanced_text = " ".join(valid_sentences)

        return {
            "original_text": text,
            "cleaned_text": cleaned,
            "enhanced_text": enhanced_text,
            "emotion": emotion,
            "sentences": valid_sentences
        }
