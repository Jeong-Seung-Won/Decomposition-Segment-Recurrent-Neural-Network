# DASR: Decomposed Attention Segment Recurrent Neural Network for Orbit Prediction

PyTorch implementation of the DASR model from our KDD 2024 paper:

> SeungWon Jeong, Soyeon Woo, Daewon Chung, Simon S. Woo, and Youjin Shin.
> **Decomposed Attention Segment Recurrent Neural Network for Orbit Prediction.** KDD 2024.
> [doi:10.1145/3637528.3671546](https://doi.org/10.1145/3637528.3671546)

DASR forecasts the six orbital elements of a satellite as a multivariate time series. It extends [SegRNN](https://arxiv.org/abs/2308.11200) in two ways:

- **Multi-Head Attention** is applied to the input before it is split into segments.
- **Tensor Train (TT) Multi-Head Attention** is applied before the GRU in both the encoder and the decoder. The query, key and value weights are stacked into one `3 x D x D` tensor and decomposed into three TT cores, which reduces parameters when the hidden size is large.

## Results

All numbers are from the paper. The data are one-minute orbital elements of three operational KARI satellites for 2016, with January to November used for training and December for testing. Values are the mean MSE of three runs. The first table takes each model at its best hidden size.

| Model | KOMPSAT-3 | KOMPSAT-3A | KOMPSAT-5 |
|---|---:|---:|---:|
| Best baseline | 0.00121383 (Bi-LSTM) | 0.00969054 (DLinear) | 0.00005914 (Bi-LSTM) |
| **DASR** | **0.00013940** | **0.00098952** | **0.00002763** |
| Improvement | 88.52% | 89.79% | 53.28% |

Ablation at hidden size 256 (Tables 3 and 4 of the paper):

| Model | KOMPSAT-3 | KOMPSAT-3A | KOMPSAT-5 | Parameters |
|---|---:|---:|---:|---:|
| SegRNN | 0.00374528 | 0.01765216 | 0.00079435 | 399,237 |
| SegRNN + attention | 0.00386698 | 0.01079840 | 0.00004286 | 666,157 |
| **SegRNN + attention + TT (DASR)** | **0.00013940** | **0.00125097** | **0.00002763** | 433,718 |

At this size, TT decomposition uses 34.9% fewer parameters than the undecomposed attention model. At hidden sizes 32 and 64 it uses more parameters, because the TT cores are larger than the small matrices they replace.

## Quick start

```bash
pip install -r requirements.txt
python example.py
```

`example.py` trains a small DASR for 400 steps on synthetic periodic data, then compares it with repeating the last value. It runs on a CPU and needs no download. It checks that the code works and does not reproduce the paper's results.

## Usage

```python
import torch
from DASR import DASR

model = DASR(
    batch_size=60, input_dim=128, enc_in=6, rank=[1, 3, 60, 1],
    seq_len=120, pred_len=60, patch_len=20,
    nhead=6, dropout=0.1, hidden_dim=128,
)
y = model(torch.randn(60, 120, 6))   # (batch, seq_len, enc_in) -> (60, 60, 6)
```

| Argument | Meaning |
|---|---|
| `enc_in` | Number of input channels (6 orbital elements) |
| `seq_len`, `pred_len` | Look-back window and forecast horizon. Both must be multiples of `patch_len` |
| `patch_len` | Segment length |
| `hidden_dim` | GRU hidden size (the paper tests 32, 64, 128 and 256) |
| `input_dim` | Size `D` of the attention weights that are decomposed. Must be at least `rank[2]` |
| `rank` | TT ranks. The paper uses `[1, 3, 60, 1]` |
| `nhead` | Heads of the input attention. Must divide `enc_in` |

`batch_size * enc_in` must be a multiple of `rank[2]`, because the TT attention arranges the batch in groups of that size. With 6 channels and rank 60, use a batch size that is a multiple of 10.

## Files

| File | Content |
|---|---|
| `DASR.py` | The full model |
| `TTMultiheadAttention.py` | TT Multi-Head Attention |
| `TTLinear.py` | Tensor Train decomposition of the query, key and value weights |
| `example.py` | Runnable check on synthetic data |

The KOMPSAT data, the training script and the trained weights are not included. A model built from this code reports a parameter count that differs from the paper's table, because the exact window settings of that table are not recorded here and the code also registers layers that the forward pass does not use.

## Citation

```bibtex
@inproceedings{jeong2024dasr,
  title     = {Decomposed Attention Segment Recurrent Neural Network for Orbit Prediction},
  author    = {Jeong, SeungWon and Woo, Soyeon and Chung, Daewon and Woo, Simon S. and Shin, Youjin},
  booktitle = {Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '24)},
  year      = {2024},
  doi       = {10.1145/3637528.3671546}
}
```
