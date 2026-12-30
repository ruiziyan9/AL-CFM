"""Tier 1 Reverse Bridge: evaluate a trained CITNP checkpoint directly on
saved native ABCI GP-ANM environments (contexts + ground-truth quadrature
densities exported from `chritoth/active-bayesian-causal-inference`).

Expected input directory `<env_dir>` containing `*.npz` files, each with:
  - `ctx_x`:              [N_ctx, D] float64 context values
  - `ctx_int`:            [N_ctx, D] bool intervention mask
  - `treatment`:          int (0-based T)
  - `outcome`:            int (0-based Y)
  - `psi`:                [Q] float64 query intervention values
  - `quadrature_grid`:    [Q, G] float64 y-grid
  - `quadrature_weights`: [Q, G] float64 trapezoidal weights
  - `log_p_true`:         [Q, G] float64 ground-truth log p(Y | do(X_T = psi))
  - optional metadata: `env_name`, `step`, `condition`, `kl_abci`

Evaluates `KL(p_true || q_citnp)` on the exact same quadrature grid and writes
`<out_csv>` for direct apples-to-apples comparison on ABCI's home-turf GP-ANMs.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch


def evaluate_directory(
    ckpt: str,
    model_config: str | None,
    env_dir: str,
    device: str,
    batch_size: int = 32,
) -> pd.DataFrame:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from causal_active_learning.context import ExperimentalContext
    from causal_active_learning.distributions import (
        EvaluatedUnivariateDensity,
        kl_divergence_density_to_mixture,
    )
    from causal_active_learning.integrations.citnp.model import (
        CITNPPredictiveModel,
    )
    from CITNP.evaluation.model_api import load_model

    files = sorted(glob.glob(os.path.join(env_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(f"No .npz environment files found in {env_dir}")

    probe = np.load(files[0])
    D = int(probe["ctx_x"].shape[1])
    model = load_model(ckpt, model_config, device, num_nodes=D)
    adapter = CITNPPredictiveModel(
        model, device, inference_batch_size=batch_size
    )

    rows = []
    for path in files:
        d = np.load(path)
        ctx = ExperimentalContext(
            torch.as_tensor(d["ctx_x"], dtype=torch.float64),
            torch.as_tensor(d["ctx_int"], dtype=torch.bool),
        )
        T = int(d["treatment"])
        Y = int(d["outcome"])
        psi = torch.as_tensor(d["psi"], dtype=torch.float64)
        truth = EvaluatedUnivariateDensity(
            points=torch.as_tensor(d["quadrature_grid"], dtype=torch.float64),
            weights=torch.as_tensor(
                d["quadrature_weights"], dtype=torch.float64
            ),
            log_density=torch.as_tensor(d["log_p_true"], dtype=torch.float64),
        )
        pred = adapter.predict_query([ctx], T, Y, psi)[0]
        kl = float(kl_divergence_density_to_mixture(truth, pred).mean().item())
        rec = {
            "file": os.path.basename(path),
            "env_name": str(d["env_name"]) if "env_name" in d.files else os.path.basename(path),
            "condition": str(d["condition"]) if "condition" in d.files else "",
            "step": int(d["step"]) if "step" in d.files else 0,
            "n_ctx": int(ctx.num_rows),
            "T": T,
            "Y": Y,
            "kl_citnp": kl,
        }
        if "kl_abci" in d.files:
            rec["kl_abci"] = float(d["kl_abci"])
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Evaluate CITNP on exported native ABCI GP-ANM environments."
    )
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model_config", default=None)
    p.add_argument("--env_dir", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    df = evaluate_directory(
        args.ckpt, args.model_config, args.env_dir, args.device, args.batch_size
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(df)} evaluations -> {args.out_csv}")
    cols = ["kl_citnp"] + (["kl_abci"] if "kl_abci" in df.columns else [])
    if (df["condition"] != "").any():
        print(df.groupby("condition")[cols].mean().to_string())
    else:
        print(df[cols].mean().to_string())


if __name__ == "__main__":
    main()
