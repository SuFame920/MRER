# MRER

**Multi-relation multimodal interaction and emotion reconstruction for emotion-cause pair extraction in conversations**

Official implementation of our paper in **Applied Soft Computing**.

[Paper](https://doi.org/10.1016/j.asoc.2026.116894) | [Overview](#overview) | [Results](#main-results) | [Getting started](#getting-started) | [Citation](#citation)

## Overview

MRER extracts emotion-cause pairs from conversations by jointly modeling textual, acoustic and visual information. It combines two components:

- **Multi-relation multimodal interaction.** Independent global, intra-speaker and local relation encoders capture cross-modal interactions under different conversational relations. Their outputs are combined through element-wise max pooling and a residual gate.
- **Cause-guided emotion reconstruction and alignment.** Paired causes reconstruct the target emotion representation, while semantic hard negatives and supervised distributional alignment strengthen the connection between the emotion and cause tasks.

[![Overview of the MRER framework](assets/images/Fig2.png)](assets/images/Fig2.pdf)

*The MRER framework. Click the figure to open the vector PDF.*

<details>
<summary>Task example: emotion-cause pairs in a multimodal conversation</summary>

<img src="assets/images/Fig1.png" alt="A multimodal conversation with utterance-level emotion labels and annotated cause indices" width="650">

Each utterance includes text, audio and video. Emotion labels appear in parentheses, and dashed boxes identify the corresponding cause utterances. [Vector PDF](assets/images/Fig1.pdf).

</details>

## Main results

Pair extraction F1 scores (%) reported in **Table 3 of the paper**. Bold and underline indicate the best and second-best F1 scores among the compared methods.

| Method | ECF | ConvECPE | MECAD |
| --- | ---: | ---: | ---: |
| MMGCN | 37.48<sup>a</sup> | 42.11<sup>a</sup> | 35.85 |
| MM-DFN | 38.10<sup>a</sup> | 48.50<sup>a</sup> | 36.47 |
| MulT | 39.02<sup>a</sup> | 48.74<sup>a</sup> | 39.83 |
| GPT-4o | 42.78<sup>*</sup> | - | 40.70<sup>*</sup> |
| UniMSE | 49.08<sup>a</sup> | 46.69<sup>a</sup> | 41.03 |
| GA2MIF | 50.16<sup>a</sup> | 47.40<sup>a</sup> | 42.88 |
| MECPE-2steps | 51.32<sup>a</sup> | 50.36 | 42.74 |
| UniMEEC | 54.61<sup>*</sup> | 50.51<sup>*</sup> | 46.60 |
| M3HG | 54.88<sup>*</sup> | 50.93 | 49.63 |
| HiLo | 55.45<sup>*</sup> | 51.54 | 48.53 |
| MTML | <ins>55.72</ins><sup>*</sup> | <ins>52.10</ins> | <ins>49.70</ins> |
| **MRER (Ours)** | **56.84** | **52.99** | **51.07** |

MRER improves Pair F1 over the strongest compared baseline by **1.12**, **0.89** and **1.37** percentage points on ECF, ConvECPE and MECAD, respectively.

<sup>a</sup> Results retrieved from Hu et al. (2024), UniMEEC. <sup>*</sup> Results cited directly from the original papers. Unmarked baseline results were reproduced by the authors, as described in the paper. A dash denotes a result not reported in the main table.

<details>
<summary>Full main-table results: precision, recall and F1 for all three tasks</summary>

### ECF

| Method | Emotion P | Emotion R | Emotion F1 | Cause P | Cause R | Cause F1 | Pair P | Pair R | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMGCN<sup>a</sup> | - | - | - | 56.51 | 54.82 | 55.30 | 35.43 | 38.19 | 37.48 |
| MM-DFN<sup>a</sup> | - | - | - | 54.28 | 56.35 | 55.17 | 37.90 | 39.08 | 38.10 |
| MulT<sup>a</sup> | - | - | - | 55.19 | 53.43 | 54.79 | 30.48 | 37.85 | 39.02 |
| GPT-4o<sup>*</sup> | 45.17 | 78.62 | 57.37 | 57.02 | 84.85 | 68.21 | 32.90 | 61.13 | 42.78 |
| UniMSE<sup>a</sup> | - | - | - | 56.55 | 57.09 | 56.73 | 44.48 | 54.25 | 49.08 |
| GA2MIF<sup>a</sup> | - | - | - | 56.48 | 58.33 | 56.67 | 46.15 | 54.26 | 50.16 |
| MECPE-2steps<sup>a</sup> | - | - | - | 57.76 | 56.71 | 57.09 | 49.43 | 53.76 | 51.32 |
| UniMEEC<sup>*</sup> | - | - | - | 59.87 | 58.85 | 59.18 | 49.88 | 59.29 | 54.61 |
| M3HG<sup>*</sup> | 71.36 | 75.11 | 73.19 | 72.32 | 68.40 | 70.30 | 58.03 | 52.05 | 54.88 |
| HiLo<sup>*</sup> | 75.46 | 83.66 | 79.35 | 65.72 | 80.31 | 72.28 | 51.78 | 59.69 | 55.45 |
| MTML<sup>*</sup> | 77.69 | 81.71 | **79.65** | 68.98 | 78.25 | <ins>73.29</ins> | 58.53 | 53.22 | <ins>55.72</ins> |
| **MRER (Ours)** | 76.28 | 83.25 | <ins>79.61</ins> | 69.12 | 78.70 | **73.60** | 56.20 | 57.49 | **56.84** |

### ConvECPE

| Method | Emotion P | Emotion R | Emotion F1 | Cause P | Cause R | Cause F1 | Pair P | Pair R | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMGCN<sup>a</sup> | - | - | - | 78.57 | 74.52 | 76.07 | 42.18 | 42.67 | 42.11 |
| UniMSE<sup>a</sup> | - | - | - | 80.37 | 73.09 | 75.58 | 44.24 | 49.33 | 46.69 |
| GA2MIF<sup>a</sup> | - | - | - | 81.42 | 75.36 | 78.71 | 46.54 | 48.59 | 47.40 |
| MM-DFN<sup>a</sup> | - | - | - | 79.84 | 74.11 | 76.90 | 46.79 | 50.36 | 48.50 |
| MulT<sup>a</sup> | - | - | - | 75.15 | 71.43 | 73.05 | 44.61 | 52.59 | 48.74 |
| MECPE-2steps | 80.15 | 78.82 | 79.48 | 72.87 | 84.64 | 78.32 | 52.60 | 48.30 | 50.36 |
| UniMEEC<sup>*</sup> | - | - | - | 87.21 | 92.95 | **89.88** | 50.61 | 50.41 | 50.51 |
| M3HG | 82.12 | 86.65 | 84.32 | 80.86 | 78.21 | 79.51 | 52.51 | 49.44 | 50.93 |
| HiLo | 84.58 | 87.98 | 86.25 | 76.28 | 84.06 | 79.98 | 50.01 | 53.17 | 51.54 |
| MTML | 85.82 | 89.12 | <ins>87.44</ins> | 75.46 | 85.71 | 80.26 | 51.12 | 53.12 | <ins>52.10</ins> |
| **MRER (Ours)** | 89.06 | 90.06 | **89.56** | 77.75 | 83.98 | <ins>80.74</ins> | 52.15 | 53.85 | **52.99** |

### MECAD

| Method | Emotion P | Emotion R | Emotion F1 | Cause P | Cause R | Cause F1 | Pair P | Pair R | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMGCN | 49.89 | 52.33 | 51.08 | 53.14 | 56.33 | 54.69 | 34.23 | 37.64 | 35.85 |
| MM-DFN | 45.39 | 54.04 | 49.34 | 56.51 | 54.24 | 55.35 | 33.86 | 39.52 | 36.47 |
| MulT | 47.62 | 53.48 | 50.38 | 58.90 | 54.77 | 56.76 | 38.42 | 41.35 | 39.83 |
| GPT-4o<sup>*</sup> | 71.41 | 63.69 | 67.33 | 65.03 | 69.26 | 67.08 | 39.68 | 41.77 | 40.70 |
| UniMSE | 53.12 | 49.64 | 51.32 | 56.56 | 59.14 | 57.82 | 38.60 | 43.79 | 41.03 |
| GA2MIF | 50.59 | 54.43 | 52.44 | 64.98 | 61.76 | 63.33 | 42.15 | 43.64 | 42.88 |
| MECPE-2steps | 59.73 | 55.75 | 57.67 | 68.68 | 62.88 | 65.65 | 40.17 | 45.66 | 42.74 |
| UniMEEC | 60.73 | 65.45 | 63.00 | 68.11 | 65.79 | 66.93 | 44.33 | 49.12 | 46.60 |
| HiLo | 58.66 | 66.54 | 62.35 | 64.65 | 75.88 | 69.82 | 44.31 | 53.64 | 48.53 |
| M3HG | 66.26 | 73.03 | 69.48 | 62.42 | 72.54 | 67.10 | 52.42 | 47.12 | 49.63 |
| MTML | 68.93 | 71.04 | <ins>69.97</ins> | 65.49 | 78.35 | <ins>71.35</ins> | 50.64 | 48.79 | <ins>49.70</ins> |
| **MRER (Ours)** | 69.69 | 73.43 | **71.51** | 67.93 | 77.12 | **72.23** | 49.96 | 52.23 | **51.07** |

</details>

## Getting started

### Installation

Use Python 3.12. Install PyTorch 2.5.1 for the CUDA version supported by your machine, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Alternatively, from the repository directory:

```bash
conda env create -f environment.yaml
conda activate mrer
```

GPU training requires a CUDA-enabled PyTorch installation. The data check and small workloads also support CPU execution. The configured text models are `roberta-base` for ECF and ConvECPE and `hfl/chinese-roberta-wwm-ext` for MECAD. A local model directory can be supplied with `--bert-path`.

### Data preparation

Follow [docs/DATA.md](docs/DATA.md) and place files under `data/dataset/ecf`, `data/dataset/convecpe` and `data/dataset/mecad`. Check each dataset before starting training:

```bash
python main.py --dataset ecf --check-data
python main.py --dataset convecpe --check-data
python main.py --dataset mecad --check-data
```

These checks do not load or download a text model. For a separate data location, pass `--data-dir /path/to/data`; it must contain `dataset/<dataset>/`.

### Training

```bash
python main.py --dataset ecf
python main.py --dataset convecpe
python main.py --dataset mecad
```

Configuration files are in `configs/`. They use batch size 4, 20 epochs, three warm-up epochs and seed 42. The model uses annotated pairs during the first three training epochs and predicted pairs thereafter for reconstruction. Distributional alignment uses annotated positive pairs throughout.

To select a device, pretrained model directory and output directory:

```bash
python main.py --dataset ecf --device cuda:0 --bert-path /path/to/roberta-base --output-dir runs/ecf/run42
```

By default, outputs are written to `runs/<dataset>/<timestamp>/`:

| File | Content |
| --- | --- |
| `best.pt` | Checkpoint selected by validation Pair F1 |
| `config.yaml` | Resolved run settings and label mappings |
| `history.json` | Training loss and validation metrics by epoch |
| `metrics.json` | Best validation metrics and final test metrics |
| `terminal.log` | Console output |

The test split is evaluated once after training, using the best validation checkpoint. Precision, recall and F1 are stored as fractions and printed as percentages. To run another training seed, pass `--seed 40`, for example.

### Evaluation

```bash
python main.py --dataset ecf --mode evaluate --checkpoint runs/ecf/run42/best.pt --config runs/ecf/run42/config.yaml
```

Use the configuration saved with the checkpoint. `--bert-path` and `--data-dir` can override directories moved to another machine. Evaluation checkpoints must be produced by this release.

## Citation

```bibtex
@article{zhao2026mrer,
  title = {MRER: Multi-relation multimodal interaction and emotion reconstruction for emotion-cause pair extraction in conversations},
  author = {Zhao, Xiaofeng and Chen, Kejia and Wang, Zhenqing and Lan, Jie},
  journal = {Applied Soft Computing},
  year = {2026},
  doi = {10.1016/j.asoc.2026.116894}
}
```

## License

The code is available under the [Apache License 2.0](LICENSE). Dataset access and use remain subject to the original dataset terms; see [docs/DATA.md](docs/DATA.md).
