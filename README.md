# ReSPLIN

**Region-wise structured pruning and low-rank factorization for energy-efficient LLM inference**

ReSPLIN compresses pretrained decoder-only language models without retraining or fine-tuning. It makes the weight matrices physically smaller instead of masking them, so the savings show up as measured GPU prefill energy and throughput.

> **Status:** Code is being prepared for release. This page currently describes the method and results.

![ReSPLIN drawn as a mushroom: Root layers at both ends kept dense, Stem layers with narrowed MLPs, and Cap layers split into low-rank factors](assets/overview.png)

**[Open the interactive guide](https://farizanai.github.io/github.io/resplin/)** to explore the layers, try the pruning steps and compare results.

## How it works

ReSPLIN splits the transformer layers into three regions and treats each one differently.

| Region | Layers | Treatment |
|---|---|---|
| **Root** | First two and last two | Kept dense, because they are the most sensitive |
| **Stem** | About the first two-thirds of the remaining layers | Structured MLP channel pruning, guided by activation and weight saliency |
| **Cap** | The other third | CapSVD: activation-weighted low-rank factorization of selected query and output projections |

All decisions are made offline from a small calibration set. The compressed model is static, with no masks or routing at inference time.

## Pseudocode

```text
Input: pretrained model with L layers, calibration data

Stage 1: divide the layers
  Root ← layers 1, 2, L−1, L                  // kept dense
  N_stem ← ceil(2/3 × (L − 4))
  Stem ← layers 3 to 2 + N_stem
  Cap  ← layers 3 + N_stem to L − 2

Stage 2: prune the Stem MLPs
  score each channel: activation strength × downstream weight strength
  while mean pruning ratio < Stem target:
      raise the ratio of the layer where the next step costs least
  keep the top-scoring channels in each layer // rounded up to a multiple of 64
  shrink the gate, up and down matrices together

Stage 3: factorize Cap attention (CapSVD)
  rerun calibration data through the Stem-pruned model
  for each query and output projection W:
      D ← root-mean-square size of each input
      U, Σ, V ← SVD(W D)
      r ← effective rank × 1.25, rounded up to a multiple of 16
      r ← limited by the compression target and break-even rank
      skip if the parameter saving is 1% or less
  replace up to N_max projections that save the most with A B

Output: static compressed model
```

## Results

### Compared with other methods

![Scatter plot of energy saving against perplexity increase for eight compression methods. ReSPLIN and SliceGPT are the only two that save energy, and ReSPLIN loses much less quality](assets/tradeoff.png)

LLaMA 3.2 1B Instruct on C4 at 8,192 tokens. ReSPLIN saves 6.2% energy for a perplexity increase of 4.7. SliceGPT saves 12.4% for an increase of 19.0.

### Across models

![Bar charts of perplexity, energy and throughput for three models, dense and with ReSPLIN](assets/models.png)

C4 dataset, about 10% parameter reduction (30% Stem target, 20% Cap target). Lower perplexity (PPL) is better.

| Model | Context | Dense PPL | ReSPLIN PPL | Energy saving | Throughput gain |
|---|---:|---:|---:|---:|---:|
| LLaMA 3.2 1B | 8,192 | 20.82 | 25.57 | 6.2% | 6.93% |
| LLaMA 3.2 1B | 16,384 | 20.89 | 25.56 | 5.8% | 6.12% |
| LLaMA 3.2 3B | 8,192 | 15.26 | 19.43 | 6.9% | 7.5% |
| LLaMA 3.2 3B | 16,384 | 15.32 | 19.28 | 6.4% | 6.3% |
| Qwen 2.5 3B | 8,192 | 12.46 | 14.25 | 8.7% | 10.1% |
| Qwen 2.5 3B | 16,384 | 12.72 | 14.42 | 8.0% | 8.7% |

The full numbers are in [`results/`](results).

### Measurement setup

- **GPU:** NVIDIA RTX 5000 Ada, 32 GB
- **Precision:** BF16, with PyTorch scaled dot-product attention
- **Energy:** full-model prefill energy per input token, from NVML power sampled at 100 Hz with idle power subtracted
- **Calibration:** English C4 training split, in 1,024-token sequences (512 for Stem, 16 for Cap)

## Installation and usage

Instructions will be added with the code release.

## Citation

Citation details will be added on publication.

## License

To be added with the code release.
