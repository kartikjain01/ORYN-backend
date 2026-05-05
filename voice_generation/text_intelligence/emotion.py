class EmotionAnalyzer:
    def __init__(self):
        pass

    def analyze(self, text: str):
        text_lower = text.lower()

        if any(word in text_lower for word in ["happy", "great", "amazing", "excited", "wonderful"]):
            emotion = "happy"
        elif any(word in text_lower for word in ["sad", "unhappy", "down", "depressed", "bad"]):
            emotion = "sad"
        elif any(word in text_lower for word in ["angry", "furious", "annoyed", "frustrated"]):
            emotion = "angry"
        elif any(word in text_lower for word in ["fear", "scared", "afraid", "nervous"]):
            emotion = "fear"
        elif any(word in text_lower for word in ["love", "care", "affection"]):
            emotion = "love"
        else:
            emotion = "neutral"

        return {
            "emotion": emotion
        }
