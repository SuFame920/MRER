"""Validate the released data layout without loading a pretrained text model."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


FILES = {
    "ecf": ("train.txt", "valid.txt", "test.txt", "video_id_mapping.npy",
            "audio_embedding_6373.npy", "video_embedding_4096.npy"),
    "convecpe": ("IEMOCAP_emotion_cause_features.pkl", "convecpe_splits.json"),
    "mecad": ("train_data_pair.json", "valid_data_pair.json", "test_data_pair.json",
              "video_id_mapping.npy", "audio_embedding_1024.npy", "video_embedding_1920.npy"),
}


def _array(root, filename, dimension, errors):
    path = root / filename
    if not path.is_file():
        return None
    try:
        table = np.load(path, mmap_mode="r", allow_pickle=False)
        if table.ndim != 2 or table.shape[1] != dimension:
            errors.append(f"{path}: expected [utterances, {dimension}], got {table.shape}")
            return None
        return table
    except (OSError, ValueError) as exc:
        errors.append(f"{path}: {exc}")
        return None


def _mapping(root, errors):
    path = root / "video_id_mapping.npy"
    if not path.is_file():
        return None
    try:
        mapping = np.load(path, allow_pickle=True).item()
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected a non-empty dictionary mapping utterance keys to row indices")
        if any(not isinstance(value, (int, np.integer)) or value < 0 for value in mapping.values()):
            raise ValueError("all feature row indices must be non-negative integers")
        return {str(key): value for key, value in mapping.items()}
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"{path}: {exc}")
        return None


def check_data(dataset, dataset_root):
    """Return missing/invalid input messages; an empty list means inputs are ready."""
    if dataset not in FILES:
        raise ValueError(f"Unsupported dataset: {dataset}")
    root = Path(dataset_root)
    errors = [f"Missing: {root / name}" for name in FILES[dataset] if not (root / name).is_file()]
    if dataset == "convecpe":
        pickle_path = root / FILES[dataset][0]
        split_path = root / FILES[dataset][1]
        if not pickle_path.is_file() or not split_path.is_file():
            return errors
        try:
            with pickle_path.open("rb") as handle:
                payload = pickle.load(handle, encoding="latin1")
            if not isinstance(payload, (list, tuple)) or len(payload) < 12:
                raise ValueError("expected the 12-field ConvECPE feature pickle")
            conv_ids = set(payload[0])
            splits = json.loads(split_path.read_text(encoding="utf-8"))
            groups = [list(splits[key]) for key in ("train", "dev", "test")]
            ids = [cid for group in groups for cid in group]
            if any(not group for group in groups) or len(ids) != len(set(ids)) or set(ids) != conv_ids:
                errors.append("ConvECPE splits must be non-empty, disjoint and cover every conversation exactly once.")
            for field, dimension, name in ((7, 100, "audio"), (8, 512, "video")):
                dims = {np.asarray(vector).reshape(-1).size
                        for conversation in payload[field].values() for vector in conversation}
                if dims != {dimension}:
                    errors.append(f"ConvECPE {name}: expected dimension {dimension}, got {sorted(dims)}")
        except (OSError, ValueError, TypeError, KeyError, pickle.UnpicklingError) as exc:
            errors.append(f"ConvECPE inputs: {exc}")
        return errors

    audio_dim, video_dim = (6373, 4096) if dataset == "ecf" else (1024, 1920)
    audio = _array(root, f"audio_embedding_{audio_dim}.npy", audio_dim, errors)
    video = _array(root, f"video_embedding_{video_dim}.npy", video_dim, errors)
    mapping = _mapping(root, errors)
    if audio is not None and video is not None and len(audio) != len(video):
        errors.append(f"Audio/video row counts differ: {len(audio)} and {len(video)}")
    for table, name in ((audio, "audio"), (video, "video")):
        if mapping and table is not None and max(mapping.values()) >= len(table):
            errors.append(f"Mapping contains row indices outside the {name} table.")
    if dataset == "mecad":
        known_conversations = set()
        missing_keys = []
        for split in ("train", "valid", "test"):
            path = root / f"{split}_data_pair.json"
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, dict) or not payload:
                    raise ValueError("expected a non-empty conversation dictionary")
                if known_conversations.intersection(payload):
                    errors.append(f"{path}: conversation IDs overlap another split")
                known_conversations.update(payload)
                if mapping:
                    for conv_id, raw_conversation in payload.items():
                        conversation = raw_conversation[0] if (len(raw_conversation) == 1 and isinstance(raw_conversation[0], list)) else raw_conversation
                        for position, utterance in enumerate(conversation, start=1):
                            try:
                                turn = int(utterance.get("turn", position))
                            except (TypeError, ValueError):
                                turn = position
                            video_name = str(utterance.get("video", "")).strip()
                            basename = video_name.replace("\\", "/").rsplit("/", 1)[-1]
                            stem = basename.rsplit(".", 1)[0]
                            candidates = [f"{split}|{conv_id}|{turn}", video_name,
                                          video_name.replace("\\", "/"), basename, stem]
                            if not any(key and key in mapping for key in candidates):
                                missing_keys.append(f"{split}|{conv_id}|{turn}|{video_name}")
            except (OSError, ValueError) as exc:
                errors.append(f"{path}: {exc}")
        if missing_keys:
            errors.append(f"MECAD feature mapping misses {len(missing_keys)} annotated utterances; examples: {missing_keys[:5]}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(FILES))
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing this dataset's inputs")
    args = parser.parse_args()
    errors = check_data(args.dataset, args.data_dir)
    for message in errors:
        print(message)
    if not errors:
        print(f"{args.dataset}: required inputs and feature dimensions are valid.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
