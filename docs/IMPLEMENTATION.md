# Implementation notes

## Paper settings

The implementation follows the model and losses in Sections 3.2 to 3.6. The three relation encoders have independent parameters, RMSNorm, eight attention heads and element-wise max fusion. The appraiser uses a shared bottleneck MLP with LayerNorm and LeakyReLU. The reconstruction target is detached from the gradient graph.

The pair score combines a scalar biaffine term and a linear projection of relative positions. Binary logits are `[0, s_ij]`; the final distribution receives one cross-entropy loss. Emotion and cause cross-entropies have unit weights. Cause aggregation uses a softmax over the selected causes' pair scores. Semantic substitution preserves the replaced cause's original aggregation weight. The distributional alignment score is negative Jensen?Shannon divergence divided by temperature.

| Setting | ECF | ConvECPE | MECAD |
| --- | --- | --- | --- |
| Batch size | 4 | 4 | 4 |
| Epochs | 20 | 20 | 20 |
| Reconstruction warm-up epochs | 3 | 3 | 3 |
| Text hidden size | 768 | 768 | 768 |
| Audio feature size | 6373 | 100 | 1024 |
| Visual feature size | 4096 | 512 | 1920 |
| Task representation size | 384 | 384 | 384 |
| Relation layers | 2 | 1 | 2 |
| Attention heads | 8 | 8 | 8 |
| Dropout | 0.2 | 0.2 | 0.2 |
| Local window | 2 | 5 | 3 |
| Text learning rate | 1e-6 | 1e-5 | 1e-5 |
| Other learning rate | 1e-5 | 1e-4 | 1e-4 |
| Reconstruction weight | 0.2 | 0.5 | 0.2 |
| Alignment weight | 0.35 | 0.4 | 0.1 |

## Additional implementation choices

The paper does not specify every numerical or parameterization detail. The release uses a feed-forward expansion factor of 2, GELU in the Transformer feed-forward block, a 192-dimensional appraiser bottleneck, reconstruction temperature 1, alignment temperature 0.1 and distribution smoothing temperature 1. Relative positions use signed sinusoidal embeddings with a learned linear projection. Utterance positions are also encoded sinusoidally before the relation stacks, retaining the source implementation's positional information. LeakyReLU uses the PyTorch default negative slope of 0.01.

AdamW uses zero weight decay, epsilon 1e-8, gradient clipping at norm 1, and a linear learning-rate schedule without optimizer warm-up. This optimizer schedule is separate from the reconstruction branch's three-epoch warm-up. Per-utterance token limits are 30, 60 and 50 for ECF, ConvECPE and MECAD; packed sequences contain at most 512 tokens. Audio and visual features are not clipped. These defaults are explicit in the configuration files.

After reconstruction warm-up, selected causes come from predicted pairs, while substitution candidates exclude annotated causes, as described in the paper. Those sets can overlap if a predicted pair is incorrect. The implementation retains that definition. If a dialogue has no non-cause candidate, its ordinary reconstruction error remains active and its substitution term is zero. An empty predicted cause set has no reconstruction term.

Evaluation keeps only candidate pairs whose cause occurs before or at the emotion utterance. A candidate is filtered only if the emotion head predicts neutral and the cause head simultaneously predicts non-cause. A tie between positive and negative pair logits is negative.

## Runtime and checkpoints

Training selects checkpoints by validation Pair F1 and reports test metrics from that checkpoint. Saved checkpoints contain model state, epoch and validation metrics; evaluation loads these checkpoints with `weights_only=True`. Label and speaker mappings are saved in the run configuration and rebuilt from the same dataset during evaluation. Dataset feature dimensions are validated against the configuration.

The release has a single full-model path. It does not include parameter-search jobs, alternate fusion methods or ablation switches. Configurations encode the reported paper settings and the additional defaults above; reproducing the reported scores requires full training and evaluation on the original features and fixed splits.
