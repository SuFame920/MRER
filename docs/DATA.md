# Dataset preparation

MRER uses the original ECF, ConvECPE and MECAD annotations. The dataset inputs already present in this repository are copied without changing their contents. The repository license covers MRER code; obtain and use each source dataset under its original access conditions and license.

| Dataset | Source | Acoustic dimension | Visual dimension |
|---|---|---:|---:|
| ECF | [MECPE](https://github.com/NUSTM/MECPE) | 6373 | 4096 |
| ConvECPE | [ECPEC](https://github.com/SenticNet/ECPEC) | 100 | 512 |
| MECAD | [M3HG](https://github.com/redifinition/M3HG) | 1024 | 1920 |

Run an input check before training. These commands only inspect local files and do not download a text model.

```bash
python scripts/check_data.py --dataset ecf --data-dir data/dataset/ecf
python scripts/check_data.py --dataset convecpe --data-dir data/dataset/convecpe
python scripts/check_data.py --dataset mecad --data-dir data/dataset/mecad
```

## ECF

The repository includes `train.txt`, `valid.txt`, `test.txt` and `video_id_mapping.npy`. Download the precomputed features from the original release and place them in `data/dataset/ecf/` with these exact names:

- [audio_embedding_6373.npy](https://drive.google.com/file/d/1EhU2jFSr_Vi67Wdu1ARJozrTJtgiQrQI/view?usp=share_link), openSMILE acoustic features.
- [video_embedding_4096.npy](https://drive.google.com/file/d/1NGSsiQYDTqgen_g9qndSuha29JA60x14/view?usp=share_link), 3D-CNN visual features.

Each feature table is a two-dimensional NumPy array. The supplied mapping links each `dia<dialogue_id>utt<utterance_id>` key to the same row in both tables. Utterance indices in the annotations are one-based.

## ConvECPE

`data/dataset/convecpe/` contains `IEMOCAP_emotion_cause_features.pkl` and `convecpe_splits.json`. The existing fixed split contains 100 training, 20 validation and 31 test conversations. Its `train`, `dev` and `test` lists are disjoint and cover the 151 conversations in the feature pickle. No split is generated at training time.

The pickle retains the original twelve-field structure. Fields 7 and 8 contain the acoustic and visual feature maps, with dimensions 100 and 512. The loader preserves the original numeric emotion labels and identifies label 2 as neutral.

## MECAD

The repository contains `train_data_pair.json`, `valid_data_pair.json` and `test_data_pair.json`. Add these precomputed feature files to `data/dataset/mecad/` before training:

```text
audio_embedding_1024.npy
video_embedding_1920.npy
video_id_mapping.npy
```

The feature tables must have matching row counts and shapes `[utterances, 1024]` and `[utterances, 1920]`. The mapping is a NumPy-saved dictionary whose values are zero-based row indices. Keys can be the exact video filename, its basename or stem, or `split|conversation_id|turn`. Every annotated utterance must resolve to a valid row; missing utterances are reported instead of being silently replaced with zeros. The raw dataset is available from the linked source project; large feature tables and raw videos are not included here.

If you already have the completed original MECAD export with `min_mean_max` pooling, its acoustic and visual tables have dimensions 3072 and 5760. The original exporter concatenates minimum, mean and maximum vectors in that order. Select the middle block to obtain the mean vectors used by this release:

```bash
python scripts/prepare_mecad_features.py --input-dir /path/to/completed_mecad_export --output-dir data/dataset/mecad
```

The conversion requires the original `feature_meta.json` to confirm both `min_mean_max` pooling modes, base dimensions, completed extraction and row counts. It preserves row order and copies the mapping unchanged. It does not extract features from raw videos, guess a pooling order or overwrite existing output files. You may instead supply already prepared mean-pooled 1024-dimensional audio and 1920-dimensional visual features with their matching mapping.

## Preprocessing cache

Tokenized data is cached under the configured preprocessing directory. Cache keys include the dataset path, annotation and feature file sizes and modification times, tokenizer identity and settings, special tokens and configured feature dimensions. Existing caches from other datasets or tokenizers are not reused.
