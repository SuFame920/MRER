#!/usr/bin/env python
"""Train MRER or evaluate a saved MRER-main checkpoint."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from src.config import ROOT, absolute_path, load_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('ecf', 'convecpe', 'mecad'), default='ecf')
    parser.add_argument('--config', help='YAML configuration; defaults to configs/<dataset>.yaml')
    parser.add_argument('--bert-path', help='Hugging Face model ID or local pretrained-model directory')
    parser.add_argument('--data-dir', help='Data directory containing dataset/<dataset>/')
    parser.add_argument('--output-dir', help='Exact run directory; default runs/<dataset>/<timestamp>')
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:<index>')
    parser.add_argument('--seed', type=int, help='Override the default seed 42')
    parser.add_argument('--epochs', type=int, help='Override the default 20 epochs')
    parser.add_argument('--mode', choices=('train', 'evaluate'), default='train')
    parser.add_argument('--checkpoint', help='best.pt produced by this release; required for evaluation')
    parser.add_argument('--check-data', action='store_true', help='Check local files without loading a text model')
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.dataset, args.config)
    if args.seed is not None:
        config.seed = args.seed
    if args.epochs is not None:
        if args.epochs < 1:
            raise SystemExit('--epochs must be positive')
        config.epoch_size = args.epochs
    if args.bert_path:
        config.bert_path = args.bert_path
    config.data_dir = str(absolute_path(args.data_dir or config.data_dir))
    config.dataset_dir = str(Path(config.data_dir) / 'dataset')
    config.preprocessed_dir = str(Path(config.data_dir) / 'preprocessed')
    dataset_root = Path(config.dataset_dir) / config.dataset_name
    from scripts.check_data import check_data
    problems = check_data(config.dataset_name, dataset_root)
    if problems:
        raise SystemExit('Data preparation is incomplete:\n' + '\n'.join(f'  - {p}' for p in problems)
                         + '\nSee docs/DATA.md.')
    if args.check_data:
        print(f'[Data ready] {config.dataset_name}: {dataset_root}')
        return
    if args.mode == 'evaluate' and not args.checkpoint:
        raise SystemExit('--checkpoint is required with --mode evaluate')

    # Import training dependencies only after CLI and data checks.
    import torch
    from transformers import AutoTokenizer
    from src.loader import make_supervised_data_module
    from src.model import TextClassification
    from src.tools import enable_console_logging, load_params_bert, set_seed
    from src.trainer import MyTrainer

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    config.device = torch.device(device if args.device == 'auto' else args.device)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = absolute_path(args.output_dir) if args.output_dir else ROOT / 'runs' / args.dataset / stamp
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'train' and (output / 'best.pt').exists():
        raise SystemExit(f'{output}/best.pt already exists; choose a new --output-dir')
    config.target_dir = str(output)
    config.model_name = 'bert'
    set_seed(config.seed)
    Path(config.preprocessed_dir).mkdir(parents=True, exist_ok=True)
    console = enable_console_logging(str(output / 'terminal.log'))
    try:
        print(f'[Dataset] {config.dataset_name} | [Device] {config.device} | [Seed] {config.seed}')
        print(f'[Output] {output}')
        tokenizer = AutoTokenizer.from_pretrained(config.bert_path, use_fast=False, padding_side='right')
        saved_mappings = {key: dict(config[key]) for key in ('label_dict', 'speaker_dict')
                          if args.mode == 'evaluate' and key in config}
        train, valid, test, config = make_supervised_data_module(config, tokenizer)
        for key, saved in saved_mappings.items():
            if saved != config[key]:
                raise ValueError(f'{key} differs from the checkpoint run configuration; use the original dataset and splits')
        model = TextClassification(config, tokenizer).to(config.device)
        trainer = MyTrainer(model, config, train, valid, test)
        if args.mode == 'train':
            load_params_bert(config, model, train)
            trainer.train()
        else:
            metrics = trainer.evaluate_checkpoint(str(absolute_path(args.checkpoint)), test)
            with (output / 'metrics.json').open('w', encoding='utf-8') as handle:
                json.dump(metrics, handle, indent=2)
            print(json.dumps(metrics, indent=2))
    finally:
        console.stop()


if __name__ == '__main__':
    main()
