def generate_prosody(text: str, emotion: str):
    if emotion == "excited":
        return {"speed": 1.1}
    elif emotion == "sad":
        return {"speed": 0.9}
    return {"speed": 1.0}
