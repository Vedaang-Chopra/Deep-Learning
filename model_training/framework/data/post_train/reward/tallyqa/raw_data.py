"""Cache a reproducible image-disjoint subset of TallyQA.

The Hugging Face Cauldron mirror packages the source images alongside the
TallyQA question-answer turns.  Keeping a local PNG cache makes interrupted
collection resumable and prevents a later source change from altering a run.
"""

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

from PIL import Image


DATASET_ID = "HuggingFaceM4/the_cauldron"
DATASET_CONFIG = "tallyqa"
_ANSWER = re.compile(r"^\s*(\d+)\s*\.?\s*$")


def load_tallyqa(split="train", seed=42):
    """Stream a shuffled TallyQA source without downloading it in full."""
    from datasets import Image as DatasetImage
    from datasets import load_dataset

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=split,
        streaming=True,
        trust_remote_code=False,
    )
    # Keep image bytes undecoded so this module, rather than datasets, controls
    # Pillow decoding and error handling.
    dataset = dataset.cast_column("images", [DatasetImage(decode=False)])
    return dataset.shuffle(seed=seed, buffer_size=10_000)


def _question_and_answer(turns):
    """Choose the first integer-valued TallyQA turn for an image."""
    for turn in turns:
        match = _ANSWER.fullmatch(str(turn.get("assistant", "")))
        if not match:
            continue
        question = str(turn.get("user", "")).strip()
        question = re.sub(r"\nGive a very brief answer\.?\s*$", "", question)
        if question:
            return question, int(match.group(1))
    return None


def _decode_image(row):
    images = row.get("images", [])
    if len(images) != 1:
        raise ValueError("Expected exactly one image per TallyQA row")
    data = images[0].get("bytes")
    if not data:
        raise ValueError("TallyQA row has no image bytes")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB"), hashlib.sha256(data).hexdigest()


def _save_image(image, index, output_dir):
    filename = f"images/{index:04d}.png"
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = Image.new("RGB", image.size)
    clean.paste(image)
    clean.save(path, format="PNG")
    return filename


def _save_metadata(samples, output_dir, split, seed):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "samples.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"split": split, "seed": seed, "samples": samples}, indent=2))
    temporary.replace(path)


def load_metadata(output_dir="./tallyqa", split=None, seed=None):
    """Read cached metadata and verify that every referenced image exists."""
    folder = Path(output_dir).resolve()
    path = folder / "samples.json"
    if not path.exists():
        return []
    saved = json.loads(path.read_text())
    if (split is not None and saved["split"] != split) or (seed is not None and saved["seed"] != seed):
        raise ValueError("Use a different output_dir for another split or seed")
    samples = saved["samples"]
    if any(not (folder / row["file"]).is_file() for row in samples):
        raise FileNotFoundError("A saved image is missing from the dataset folder")
    return [dict(row, image_path=str(folder / row["file"])) for row in samples]


def prepare_tallyqa(n=1_000, output_dir="./tallyqa", split="train", seed=42):
    """Cache ``n`` unique TallyQA images, one integer-valued turn per image."""
    if n < 1:
        raise ValueError("n must be positive")
    folder = Path(output_dir).resolve()
    samples = load_metadata(folder, split, seed)
    samples = [{key: value for key, value in sample.items() if key != "image_path"}
               for sample in samples]
    seen = {sample["image_sha256"] for sample in samples}
    rejected = {"invalid_turn": 0, "invalid_image": 0, "duplicate_image": 0}

    if len(samples) < n:
        for row in load_tallyqa(split, seed):
            try:
                image, image_sha256 = _decode_image(row)
            except (OSError, ValueError):
                rejected["invalid_image"] += 1
                continue
            if image_sha256 in seen:
                rejected["duplicate_image"] += 1
                continue
            turn = _question_and_answer(row.get("texts", []))
            if turn is None:
                rejected["invalid_turn"] += 1
                continue
            question, answer = turn
            index = len(samples)
            samples.append({
                "item_id": index,
                "file": _save_image(image, index, folder),
                "image_sha256": image_sha256,
                "question": question,
                "answer": str(answer),
                "count": answer,
                "source": "TallyQA",
            })
            seen.add(image_sha256)
            _save_metadata(samples, folder, split, seed)
            if len(samples) >= n:
                break

    if len(samples) < n:
        raise RuntimeError(
            f"Requested {n} samples; saved only {len(samples)} in {folder}. "
            f"Rejected {rejected['invalid_turn']} invalid turns, "
            f"{rejected['invalid_image']} invalid images, and "
            f"{rejected['duplicate_image']} duplicate images."
        )
    return load_metadata(folder, split, seed)[:n]


def load_sample(samples, index=0):
    """Open a cached sample as a detached RGB PIL image."""
    sample = dict(samples[index])
    with Image.open(sample["image_path"]) as image:
        sample["image"] = image.convert("RGB")
    return sample
