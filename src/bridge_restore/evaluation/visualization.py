"""Individual PNGs from existing reconstructions; never rerun sampling."""
import json
from pathlib import Path
from PIL import Image
import torch


def load_visual_samples(path, split):
    if path is None:
        return []
    value = json.loads(Path(path).read_text())
    ids = value.get('sample_ids')
    if value.get('split') != split:
        raise ValueError(f'Visual sample split mismatch: expected {split}')
    if not isinstance(ids, list) or not all(isinstance(key, str) and key for key in ids):
        raise ValueError('Visual sample_ids must be a list of nonempty strings')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate visual sample IDs')
    return ids


def save_visual_examples(examples, directory, references=None):
    """Export selected reconstructions and optionally the paired reference images."""
    filenames = {key: f"{Path(key).stem}.png" for key in examples}
    if len(set(filenames.values())) != len(filenames):
        raise ValueError("Visual sample IDs produce duplicate PNG filenames")

    def save(tensor, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = ((tensor.float().clamp(-1, 1) + 1) * 127.5).round()
        Image.fromarray(pixels.to(torch.uint8).permute(1, 2, 0).numpy()).save(path)

    for sample_id, (clean, observation, reconstruction) in examples.items():
        filename = filenames[sample_id]
        save(reconstruction, directory / filename)
        if references is not None:
            save(clean, references / "gt" / filename)
            save(observation, references / "jpeg" / filename)
