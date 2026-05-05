def detect_intent(text: str):
    if "how" in text.lower():
        return "question"
    return "statement"
