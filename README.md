# MRER

Code for **MRER: Multi-relation multimodal interaction and emotion reconstruction for emotion-cause pair extraction in conversations**, Applied Soft Computing.

[Paper](https://doi.org/10.1016/j.asoc.2026.116894) ? [Data preparation](docs/DATA.md) ? [Implementation](docs/IMPLEMENTATION.md)

MRER combines three relation-specific multimodal Transformer encoders with cause-guided emotion reconstruction and supervised distributional alignment. The global, same-speaker and local views are combined with element-wise max pooling and a residual gate. Emotion recognition, cause detection and pair extraction are trained jointly.

## Installation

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

## Prepare data

Follow [docs/DATA.md](docs/DATA.md) and place files under `data/dataset/ecf`, `data/dataset/convecpe` and `data/dataset/mecad`. Check each dataset before starting training:

```bash
python main.py --dataset ecf --check-data
python main.py --dataset convecpe --check-data
python main.py --dataset mecad --check-data
```

These checks do not load or download a text model. For a separate data location, pass `--data-dir /path/to/data`; it must contain `dataset/<dataset>/`.

## Train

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

## Evaluate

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
