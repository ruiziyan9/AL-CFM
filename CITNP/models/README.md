# Model Architectures (`CITNP/models/`)

Every mixed-context model combines two orthogonal choices — an **intervention encoding** and a **prediction head** — wired together through [`registry.py`](registry.py).

## Directory Layout

```text
CITNP/models/
├── registry.py              # Single builder: resolve_model_class(), build_model_config(), build_model_from_settings()
├── checkpoints.py           # Warm-start loaders (upstream -> R1/layerwise/extra_node, R1 -> layerwise)
├── scale_conditioning.py    # Shared per-variable (log std, mean/std) scale conditioning
│
├── encoders/                # All 5 intervention encodings at the same level
│   ├── base.py              # OutcomeFreeEmbeddingMixin & shared _MixedContextMixin
│   ├── r1.py                # Input-level intervened-cell flag
│   ├── layerwise.py         # Layer-wise flag re-injection (default)
│   ├── extra_node.py        # Extra intervention-metadata node (D + 1 positions)
│   ├── regime_axis/         # Per-regime memory-token pooling
│   └── regime_axis_full/    # Two-stage full regime attention
│
└── heads/                   # Both prediction heads at the same level
    ├── marginal.py          # p(X_Y | do(X_T = t), context) — univariate Gaussian / MoG
    └── joint.py             # p(X_{-T} | do(X_T = t), context) — low-rank + diag multivariate MoG
```

## Options

### Intervention encodings (`intervention_encoding` in model YAML)

| Key | Location | Summary |
|---|---|---|
| `layerwise` *(default)* | [`encoders/layerwise.py`](encoders/layerwise.py) | Re-injects the intervention flag before every sample- and node-attention block (`share_intervention_encoder: true` by default). |
| `extra_node` | [`encoders/extra_node.py`](encoders/extra_node.py) | Adds one metadata column per row carrying `e_INT + sum_j m_ij e_j` (uses learned variable-index embeddings). |
| `reg_axis` | [`encoders/regime_axis/`](encoders/regime_axis/README.md) | Groups rows by regime and exchanges information via per-regime memory tokens. |
| `reg_axis_full` | [`encoders/regime_axis_full/`](encoders/regime_axis_full/README.md) | Two-stage attention over regimes and within-regime rows (no memory bottleneck). |
| `r1` | [`encoders/r1.py`](encoders/r1.py) | Input-level intervened-cell embedding only (original R1 baseline). |

### Prediction heads (`prediction_head` in model YAML)

| Key | Location | Summary |
|---|---|---|
| `marginal` *(default)* | [`heads/marginal.py`](heads/marginal.py) | Reads the outcome variable token `Y` and predicts a univariate MoG. |
| `joint` | [`heads/joint.py`](heads/joint.py) | Uses the encoding's outcome-free `Joint*Encoder` and predicts a K-component multivariate MoG over all non-intervened variables `X_{-T}`. |

## Usage

```python
from CITNP.models import build_model_from_settings
from CITNP.utils.config_files import load_config_mapping

settings = load_config_mapping("CITNP/experiments/configs/oracle_d5_model_l_layerwise_stats_shared_joint.yaml")
model = build_model_from_settings(settings, device="cuda", num_nodes=5)
```
