# TF-AICM

**Time-Frequency Adaptive Interaction Calibration and Modulation for Multivariate Time Series Forecasting**

This repository provides a **minimal, model-level implementation** of TF-AICM for inspecting the proposed model architecture.

## Method overview

TF-AICM is designed to adapt the utilization of cross-variable interaction representations according to the temporal and frequency characteristics of the current input window and the interaction representations.

The implementation contains the following components:

1. **Temporal-query interaction backbone.** Periodically shifted learnable temporal queries are used to generate cross-variable interaction representations through multi-head attention.
2. **Time-Frequency Interaction Utility Estimator (TF-IUE).** Temporal features and statistics are combined with frequency-domain descriptors to characterize the input and interaction representations. The frequency descriptors are computed over non-DC frequency components.
3. **Time-Frequency-Guided Dual-Level Interaction Calibration (TF-DIC).** The estimator features are used to obtain variable-level and sample-level calibration signals. The two signals are averaged to form the interaction calibration signal.
4. **Adaptive interaction fusion.** The interaction representation is fused with the input representation using a learnable, bounded scale centered at unit gain.

The utility-cue extraction branch applies stop-gradient to the input and interaction representations before calculating the temporal and frequency cues.

## Repository structure

```text
TF-AICM/
├── README.md
└── models/
    └── TFAICM.py
```

## Model implementation

The model is implemented in `models/TFAICM.py` as the class `Model`.

### Requirements

- Python
- PyTorch

Install a PyTorch build compatible with your Python and hardware environment. For example:

```bash
pip install torch
```

The exact Python, PyTorch, and CUDA versions should be selected to match the environment used for the intended application.

### Configuration interface

The model constructor receives a configuration object. The following attributes are required:

| Attribute | Description |
|---|---|
| `seq_len` | Input sequence length \(L\) |
| `pred_len` | Forecast horizon \(H\) |
| `enc_in` | Number of input variables \(C\) |
| `cycle` | Cycle length used by the temporal queries |
| `d_model` | Hidden dimension of the temporal MLP backbone |
| `dropout` | Dropout rate in the prediction head |
| `use_revin` | Whether input normalization and output de-normalization are used |

The following TF-AICM-related attributes are optional. If omitted, the defaults in the implementation are used:

| Attribute | Default | Description |
|---|---:|---|
| `max_utility_scale` | `0.2` | Upper bound of the learnable interaction-modulation scale |
| `init_utility_scale` | `0.06` | Initial value of the interaction-modulation scale |
| `utility_hidden` | `24` | Hidden dimension used by the utility estimator and calibration gates |
| `utility_dropout` | `0.05` | Dropout rate in the calibration gates |
| `freq_top_k` | `5` | Number of largest non-DC frequency-bin energies used for the concentration descriptors |
| `aicm_heads` | `4` | Number of attention heads; the implementation falls back to one head if this value does not divide `seq_len` |
| `tq_attn_dropout` | `0.5` | Dropout rate in the temporal-query multi-head attention |

## Dataset-specific fixed-gain settings

The fixed-gain comparison uses five dataset-specific interaction-gain settings. The values are listed below exactly as used for the corresponding datasets.

| Dataset | Small | Low | Neutral | High | Large |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 0.752 | 0.876 | 1.000 | 1.124 | 1.248 |
| ETTm1 | 0.588 | 0.794 | 1.000 | 1.206 | 1.412 |
| Electricity | 0.500 | 0.733 | 1.000 | 1.267 | 1.500 |
| PEMS03 | 0.588 | 0.794 | 1.000 | 1.206 | 1.412 |
| Traffic | 0.542 | 0.771 | 1.000 | 1.229 | 1.458 |
| Weather | 0.592 | 0.796 | 1.000 | 1.204 | 1.408 |

`Neutral` corresponds to a gain of `1.000`. `Adaptive` is the learned, input-dependent TF-AICM setting and is not an additional fixed-gain value in this table.

## Input and output

The `forward` method has the following interface:

```python
forecast = model(x, cycle_index)
```

- `x`: input tensor with shape `[B, L, C]`, where `B` is the batch size, `L` is the input length, and `C` is the number of variables.
- `cycle_index`: integer tensor containing one cycle position for each sample in the batch. Its shape is `[B]`.
- `forecast`: output tensor with shape `[B, H, C]`, where `H` is the prediction horizon.

## Minimal usage example

The following example illustrates how to instantiate the model and check its input/output interface. It is an interface example, not a reproduction of the paper's experimental configuration.

```python
from types import SimpleNamespace

import torch
from models.TFAICM import Model

configs = SimpleNamespace(
    seq_len=96,
    pred_len=96,
    enc_in=7,
    cycle=24,
    d_model=64,
    dropout=0.1,
    use_revin=True,
)

model = Model(configs)

x = torch.randn(8, 96, 7)
cycle_index = torch.zeros(8, dtype=torch.long)

forecast = model(x, cycle_index)
print(forecast.shape)  # torch.Size([8, 96, 7])
```

## Scope of this release

This is a **model-code release**, intended to make the core TF-AICM architecture available for inspection.

It does not include:

- the complete training and evaluation pipeline;
- dataset files or data-preparation scripts;
- scripts for all benchmark, ablation, or sensitivity experiments;
- baseline implementations;
- the Adaptive Difference-Frequency Training (ADFT) loss implementation.

Consequently, this minimal release alone is not sufficient to reproduce all experimental results reported in the paper. The ADFT objective is a training component and is not implemented in `models/TFAICM.py`.

## Relation to TQNet

TF-AICM is developed on a temporal-query-based multivariate forecasting architecture. The upstream TQNet work is:

- Paper: [Temporal Query Network for Efficient Multivariate Time Series Forecasting](https://arxiv.org/pdf/2505.12917)
- Official repository: [ACAT-SCUT/TQNet](https://github.com/ACAT-SCUT/TQNet)

Please consult the upstream repository for its original implementation and licensing terms. Any upstream-derived code redistributed with this project must retain the applicable copyright notices and comply with the original license.

## Citation

Please cite the TF-AICM paper when using this implementation. Add the final bibliographic information here once the paper's publication details are available.
