import re


def clean_text(text: str) -> str:
    # Normalize spaces
    text = re.sub(r'\s+', ' ', text)

    # Keep English + Hindi + punctuation
    text = re.sub(
        r'[^\w\s.,!?\'\u0900-\u097F]',
        '',
        text,
        flags=re.UNICODE
    )

    return text.strip()
