
def image_hash(image):
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{rgb.width}x{rgb.height}:RGB".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def sample_identity(sample):
    img_id = image_hash(sample["image"])
    question = str(sample["question"])
    answer = int(sample["answer"])
    item_key = hashlib.sha256(json.dumps(
        [img_id, question, answer], ensure_ascii=False
    ).encode()).hexdigest()
    return dict(item_key=item_key, image_id=img_id,
                item_id=str(sample["item_id"]), question=question,
                ground_truth=answer)


def prepare_dataset(cfg, out):
    samples = prepare_pixmo(n=cfg.n_samples, output_dir=str(out / f"pixmo_{cfg.n_samples}"),
                            split=cfg.dataset_split, seed=cfg.seed)
    if len(samples) != cfg.n_samples:
        warnings.warn(f"Requested {cfg.n_samples}, received {len(samples)} samples")
    if not len(samples):
        raise RuntimeError("No PixMo samples loaded")
    return samples


def load_pilot_hashes(cfg, out):
    if cfg.pilot_manifest:
        values = json.loads(Path(cfg.pilot_manifest).read_text())
        if not isinstance(values, list) or not values or not all(
            isinstance(x, str) and re.fullmatch(r"[a-f0-9]{64}", x) for x in values
        ):
            raise ValueError("Pilot manifest must be a nonempty JSON list of SHA256 image hashes")
        return set(values), "provided manifest (identity supplied by user)"
    if cfg.reconstruct_pilot:
        pilot = prepare_pixmo(n=cfg.pilot_n, output_dir=str(out / "pilot_reconstruction"),
                              split=cfg.dataset_split, seed=cfg.seed)
        if len(pilot) != cfg.pilot_n:
            raise RuntimeError("Pilot reconstruction incomplete; supply verified pilot_manifest")
        hashes = {image_hash(load_sample(pilot, index=i)["image"])
                  for i in tqdm(range(len(pilot)), desc="Pilot image IDs")}
        return hashes, "reconstructed; verify against original pilot"
    return set(), "no exclusion manifest; test is exploratory"

