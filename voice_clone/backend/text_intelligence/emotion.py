def detect_emotion(text: str) -> str:
    text = text.lower()

    if "!" in text:
        return "excited"
    elif "?" in text:
        return "curious"
    elif any(word in text for word in ["sad", "sorry", "bad"]):
        return "sad"
    elif any(word in text for word in ["great", "awesome", "good"]):
        return "happy"

    return "neutral"
