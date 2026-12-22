from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch
import torch as th


@dataclass
class BaseModelConfig:
    d_model: int
    emb_depth: int
    dim_feedforward: int
    nhead: int
    dropout: float
    num_layers_encoder: int
    num_nodes: int
    sample_attn_mode: str
    linear_attention: bool
    mean_loss_across_samples: bool
    device: str
    dtype: torch.dtype


@dataclass
class CausalInfModelConfig(BaseModelConfig):
    num_mixture_components: Optional[int] = 1
    # "none" | "stats": see CITNP.models.scale_conditioning (mixed-context models).
    scale_conditioning: str = "none"
    # reg_axis and reg_axis_full encodings only (CITNP/models/regime_axis/
    # README.md, CITNP/models/regime_axis_full/README.md); ignored by the
    # other models. None blocks = num_layers_encoder // 2.
    reg_axis_num_blocks: Optional[int] = None
    reg_axis_num_memory_tokens: int = 4  # reg_axis only
    reg_axis_target_flag: str = "injected"  # "injected" | "none"
    reg_axis_count_feature: bool = True
    # layerwise encoding only: True (the default) reuses `context_intervened`
    # as the injection code; False builds a separate `flag_code` MLP.
    share_intervention_encoder: bool = True
    # "marginal" (default): p(X_Y | do(X_T), context), one variable;
    # "joint": p(X_{-T} | do(X_T), context), all non-intervened variables
    # (CITNP/models/prediction_heads.py). The joint_* keys apply to the joint
    # head only.
    prediction_head: str = "marginal"
    joint_covariance_rank: int = 8
    joint_minimum_variance: float = 1.0e-4  # standardised scale
    # self-attention layers over each query row's variables before the head
    joint_head_node_attention_layers: int = 0
    # Per-head RMSNorm on Q and K before attention (Gemma 3 / Qwen3 / Kumo).
    qk_norm: bool = True


@dataclass
class LocalLatentConfig(BaseModelConfig):
    decoder_depth: int
    num_z_samples_train: int
    num_z_samples_eval: int


@dataclass
class DataConfig:
    """Configuration related to datasets and dataloaders."""

    batch_size: int
    num_workers: int
    cntxt_split: List[float]
    sample_size: int
    train_dtype: str
    eval_dtype: str
    pin_memory: bool = True
    normalise: bool = True


@dataclass
class OptimizerConfig:
    """Configuration related to the optimizer and scheduler."""

    optimizer: th.optim.Optimizer
    learning_rate: float
    lr_warmup_ratio: float
    scheduler: Optional[th.optim.lr_scheduler._LRScheduler] = None


@dataclass
class TrainingConfig:
    """Configuration related to the training process."""

    epochs: int
    gradient_clip_val: Optional[float] = 1.0
    device: str = "cuda" if th.cuda.is_available() else "cpu"


@dataclass
class LoggingConfig:
    """Configuration related to logging and saving."""

    save_dir: Path
    use_wandb: bool = True
    log_step: int = 500
    save_checkpoint_every_n_steps: int = 1000
    plot_validation_samples: bool = True
    num_validation_plots: int = 10
