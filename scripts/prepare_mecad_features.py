"""Select mean-pooled MECAD vectors from verified min/mean/max exports."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def prepare_features(input_dir, output_dir):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    metadata = json.loads((input_dir / "feature_meta.json").read_text(encoding="utf-8"))
    if metadata.get("extraction_complete") is not True:
        raise ValueError("feature_meta.json must confirm extraction_complete=true")
    arrays = {}
    for modality, dimension in (("audio", 1024), ("video", 1920)):
        # The original exporter defines min_mean_max as [minimum; mean; maximum].
        if metadata.get(f"{modality}_pooling") != "min_mean_max":
            raise ValueError(f"{modality}_pooling must explicitly be min_mean_max; conversion order cannot be guessed")
        if metadata.get(f"{modality}_base_feature_dim") != dimension or metadata.get(f"{modality}_feature_dim") != 3 * dimension:
            raise ValueError(f"{modality} metadata must report base dimension {dimension} and concatenated dimension {3 * dimension}")
        filename = metadata.get(f"{modality}_file", "")
        if not filename or Path(filename).name != filename:
            raise ValueError(f"{modality}_file must name a feature file inside the input directory")
        table = np.load(input_dir / filename, mmap_mode="r", allow_pickle=False)
        if table.ndim != 2 or table.shape[1] != 3 * dimension:
            raise ValueError(f"Unexpected {modality} shape: {table.shape}")
        arrays[modality] = (table, dimension)
    if len(arrays["audio"][0]) != len(arrays["video"][0]):
        raise ValueError("Audio/video row counts differ")
    count = len(arrays["audio"][0])
    if metadata.get("processed_utterances") != count or metadata.get("num_utterances") != count:
        raise ValueError("Feature row count does not match completed extraction metadata")
    mapping_path = input_dir / "video_id_mapping.npy"
    mapping = np.load(mapping_path, allow_pickle=True).item()
    if not isinstance(mapping, dict) or any(not isinstance(index, (int, np.integer)) or not 0 <= index < count for index in mapping.values()):
        raise ValueError("Invalid feature row mapping")
    outputs = [output_dir / f"{modality}_embedding_{dimension}.npy" for modality, (_, dimension) in arrays.items()]
    outputs.append(output_dir / "video_id_mapping.npy")
    if any(path.exists() for path in outputs):
        raise FileExistsError("Output files already exist; choose an empty output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    for modality, (table, dimension) in arrays.items():
        selected = table[:, dimension:2 * dimension]
        if not np.isfinite(selected).all():
            raise ValueError(f"Non-finite values in {modality} mean-pooled features")
    for modality, (table, dimension) in arrays.items():
        path = output_dir / f"{modality}_embedding_{dimension}.npy"
        np.save(path, table[:, dimension:2 * dimension])
        print(path)
    shutil.copyfile(mapping_path, output_dir / "video_id_mapping.npy")
    print(output_dir / "video_id_mapping.npy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Completed original export containing feature_meta.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for mean-pooled features and unchanged mapping")
    args = parser.parse_args()
    prepare_features(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
