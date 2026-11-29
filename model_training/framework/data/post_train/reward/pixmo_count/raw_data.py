import json
from pathlib import Path
from hashlib import sha256
from io import BytesIO

import requests
from PIL import Image


class ImageHashMismatchError(ValueError):
    """Raised when a source URL no longer serves the annotated image."""


def load_pixmo(split="validation", seed=42):
    """Stream shuffled dataset metadata without downloading all rows."""
    from datasets import load_dataset
    dataset = load_dataset("allenai/pixmo-count", split=split, streaming=True)
    return dataset.shuffle(seed=seed, buffer_size=100)


def download_image(row, timeout=15):
    """Download one original image, check its hash, and return RGB PIL image."""
    response = requests.get(row["image_url"], timeout=timeout)
    response.raise_for_status()
    data = response.content
    if sha256(data).hexdigest() != row["image_sha256"]:
        raise ImageHashMismatchError(
            "Image content no longer matches the dataset SHA-256"
        )
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def save_image(image, index, output_dir):
    """Save an image under a numeric filename; return its relative path."""
    filename = f"images/{index:04d}.png"
    path = Path(output_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    # Build a fresh image so untrusted source metadata (notably ICC profiles)
    # is not copied into the cached PNG.
    clean = Image.new("RGB", rgb.size)
    clean.paste(rgb)
    clean.save(path, format="PNG")
    return filename


def make_sample(row, index, filename):
    """Convert a dataset row into notebook-friendly metadata."""
    return {
        "item_id": index,
        "file": filename,
        "image_sha256": row["image_sha256"],
        "label": row["label"],
        "question": f"How many {row['label']} are in the image?",
        "answer": str(row["count"]),
        "count": int(row["count"]),
    }


def save_metadata(samples, output_dir, split="validation", seed=42):
    """Save the manifest atomically so progress survives interruptions."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "samples.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"split": split, "seed": seed, "samples": samples}, indent=2))
    temporary.replace(path)


def load_metadata(output_dir="./pixmo_count", split=None, seed=None):
    """Read previously saved samples; optionally check the split and seed."""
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


def prepare_pixmo(n=20, output_dir="./pixmo_count", split="validation", seed=42):
    """Stream only until n unique valid images are saved; resume existing data."""
    if n < 1:
        raise ValueError("n must be positive")
    folder = Path(output_dir).resolve()
    samples = load_metadata(folder, split, seed)
    # Keep the persisted manifest portable (relative paths only).
    samples = [{k: v for k, v in s.items() if k != "image_path"} for s in samples]
    seen = {s["image_sha256"] for s in samples}
    rejected = {"hash_mismatch": 0, "unavailable_or_invalid": 0}
    if len(samples) < n:
        for row in load_pixmo(split, seed):
            image_hash = row["image_sha256"]
            if image_hash in seen:
                continue
            try:
                image = download_image(row)
            except ImageHashMismatchError:
                rejected["hash_mismatch"] += 1
                continue
            except ValueError:
                rejected["unavailable_or_invalid"] += 1
                continue
            except (requests.RequestException, OSError):
                rejected["unavailable_or_invalid"] += 1
                continue
            index = len(samples)
            filename = save_image(image, index, folder)
            samples.append(make_sample(row, index, filename))
            seen.add(image_hash)
            save_metadata(samples, folder, split, seed)
            if len(samples) >= n:
                break
    if any(rejected.values()):
        print(
            f"Skipped {sum(rejected.values())} source rows while preparing {n} verified samples "
            f"({rejected['hash_mismatch']} changed-image hashes, "
            f"{rejected['unavailable_or_invalid']} unavailable/invalid images)."
        )
    if len(samples) < n:
        raise RuntimeError(
            f"Requested {n} samples; saved only {len(samples)} in {folder}. "
            f"Rejected {rejected['hash_mismatch']} changed-image hashes and "
            f"{rejected['unavailable_or_invalid']} unavailable/invalid images."
        )
    return load_metadata(folder, split, seed)[:n]


def _strip_png_iccp(path):
    """Remove the optional ICC profile chunk without decoding the PNG."""
    path = Path(path)
    data = path.read_bytes()
    signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(signature):
        return False

    chunks = [signature]
    changed = False
    position = len(signature)
    while position + 12 <= len(data):
        length = int.from_bytes(data[position:position + 4], "big")
        end = position + 12 + length
        if end > len(data):
            return False
        chunk_type = data[position + 4:position + 8]
        if chunk_type == b"iCCP":
            changed = True
        else:
            chunks.append(data[position:end])
        position = end
        if chunk_type == b"IEND":
            break

    if not changed:
        return False
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(b"".join(chunks))
    temporary.replace(path)
    return True


def load_sample(samples, index=0):
    """Open one saved sample as a PIL image."""
    sample = dict(samples[index])
    image_path = Path(sample["image_path"])
    try:
        opened = Image.open(image_path)
    except ValueError as exc:
        if "MAX_TEXT_CHUNK" not in str(exc) or not _strip_png_iccp(image_path):
            raise
        opened = Image.open(image_path)
    with opened as image:
        sample["image"] = image.convert("RGB")
    return sample



