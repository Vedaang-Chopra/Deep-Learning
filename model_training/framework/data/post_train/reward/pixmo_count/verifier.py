import re 

def extract_answer(raw):
    text = re.sub(r"<\|.*?\|>", "", raw).strip()
    match = re.fullmatch(r"(?:ANSWER:\s*)?(\d+)\.?", text, re.IGNORECASE)
    return int(match.group(1)) if match else None


def verify_answer(prediction, ground_truth):
    return int(prediction is not None and prediction == int(ground_truth))
