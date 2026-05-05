def analyze_syntax(text: str):
    return {
        "length": len(text),
        "num_words": len(text.split())
    }
