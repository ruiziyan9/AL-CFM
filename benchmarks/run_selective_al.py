"""Resumable parallel active-learning runner for CITNP (`ours`) or Exact BGe
Oracle (`bge`) on any experiment YAML (e.g. M2, M3, M5).

Writes per-(task, restart) shards into `<out_dir>/parts/` and merges them via
`causal_active_learning.evaluation.summaries.merge_runs` into:
  - `<out_dir>/al_steps.csv`
  - `<out_dir>/al_summary.csv`
  - `<out_dir>/al_scores.csv`, etc.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from causal_active_learning.evaluation.summaries import merge_runs  # noqa: E402
from causal_active_learning.integrations.citnp.experiment import (  # noqa: E402
    load_experiment,
)
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.evaluation.tasks import (  # noqa: E402
    rao_blackwell_graph_prior,
    resolve_graph_prior_samples,
)


def _run_shard(job: dict) -> tuple[str, float, int]:
    prefix = Path(job["prefix"])
    if Path(f"{prefix}_steps.csv").is_file() and Path(f"{prefix}_meta.json").is_file():
        return (job["tag"], 0.0, 0)

    if job["method"] == "citnp":
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "causal_active_learning.integrations.citnp",
            "run",
            "--ckpt",
            job["ckpt"],
            "--model_config",
            job["model_config"],
            "--data_config",
            job["data_config"],
            "--experiment",
            job["experiment"],
            "--seed",
            str(job["seed"]),
            "--task_indices",
            str(job["task"]),
            "--restart_indices",
            str(job["restart"]),
            "--device",
            job["device"],
            "--no_plots",
            "--out",
            str(prefix),
        ]
    else:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "causal_active_learning.integrations.citnp",
            "run-oracle",
            "--data_config",
            job["data_config"],
            "--experiment",
            job["experiment"],
            "--graph_prior_cache",
            job["graph_prior_cache"],
            "--seed",
            str(job["seed"]),
            "--task_indices",
            str(job["task"]),
            "--restart_indices",
            str(job["restart"]),
            "--strategies",
            job["strategies"],
            "--quadrature_points",
            str(job["quadrature_points"]),
            "--num_fantasies",
            str(job["num_fantasies"]),
            "--final_num_fantasies",
            str(job["final_num_fantasies"]),
            "--num_mc_samples",
            str(job["num_mc_samples"]),
            "--eval_num_mc_samples",
            str(job["eval_num_mc_samples"]),
            "--num_mixture_components",
            str(job["num_mixture_components"]),
            "--batch_chunk_size",
            str(job["batch_chunk_size"]),
            "--device",
            job["device"],
            "--no_plots",
            "--out",
            str(prefix),
        ]
        if job["allow_unfiltered_oracle"]:
            cmd.append("--allow_unfiltered_oracle")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    log_path = Path(f"{prefix}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.run(
            cmd, cwd=str(_REPO_ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT
        )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-1500:]
        raise RuntimeError(f"Shard {job['tag']} failed (exit {proc.returncode}):\n{tail}")
    return (job["tag"], elapsed, 1)


def main() -> None:
    p = argparse.ArgumentParser(description="Parallel active learning runner (CITNP or BGe).")
    p.add_argument("--method", choices=("citnp", "bge"), required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--data_config", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--model_config", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tasks", default=None)
    p.add_argument("--restarts", default=None)
    p.add_argument("--strategies", default="expected_information_gain,random,observational")
    p.add_argument("--quadrature_points", type=int, default=64)
    p.add_argument("--num_fantasies", type=int, default=32)
    p.add_argument("--final_num_fantasies", type=int, default=128)
    p.add_argument("--num_mc_samples", type=int, default=128)
    p.add_argument("--eval_num_mc_samples", type=int, default=2048)
    p.add_argument("--num_mixture_components", type=int, default=16)
    p.add_argument("--batch_chunk_size", type=int, default=128)
    p.add_argument("--graph_prior_cache", default=None)
    p.add_argument("--allow_unfiltered_oracle", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.method == "citnp" and (not args.ckpt or not args.model_config):
        raise SystemExit("--ckpt and --model_config are required for --method citnp")

    spec = load_experiment(args.experiment)
    out_dir = Path(args.out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    gp_cache = args.graph_prior_cache or str(out_dir / "graph_prior_d5.pkl")
    if args.method == "bge" and not Path(gp_cache).is_file():
        cfg = load_config(args.data_config)
        rao_blackwell_graph_prior(
            cfg,
            n=resolve_graph_prior_samples(int(spec.num_variables), None),
            seed=0,
            num_nodes=int(spec.num_variables),
            cache_path=gp_cache,
        )

    tasks = (
        [int(s) for s in args.tasks.split(",") if s.strip()]
        if args.tasks
        else list(range(spec.num_tasks))
    )
    restarts = (
        [int(s) for s in args.restarts.split(",") if s.strip()]
        if args.restarts
        else list(range(spec.restarts_per_task))
    )

    jobs = []
    for t in tasks:
        for r in restarts:
            tag = f"{args.method}_{spec.name}_t{t}_r{r}"
            jobs.append(
                dict(
                    tag=tag,
                    method=args.method,
                    task=t,
                    restart=r,
                    experiment=args.experiment,
                    data_config=args.data_config,
                    ckpt=args.ckpt,
                    model_config=args.model_config,
                    graph_prior_cache=gp_cache,
                    seed=args.seed,
                    strategies=args.strategies,
                    quadrature_points=args.quadrature_points,
                    num_fantasies=args.num_fantasies,
                    final_num_fantasies=args.final_num_fantasies,
                    num_mc_samples=args.num_mc_samples,
                    eval_num_mc_samples=args.eval_num_mc_samples,
                    num_mixture_components=args.num_mixture_components,
                    batch_chunk_size=args.batch_chunk_size,
                    allow_unfiltered_oracle=args.allow_unfiltered_oracle,
                    device=args.device,
                    prefix=str(parts_dir / f"t{t}_r{r}"),
                )
            )

    print(
        f"[{spec.name} | {args.method}] Launching {len(jobs)} shards with "
        f"{args.workers} workers on {args.device}...",
        flush=True,
    )
    t_start = time.time()
    done = ran = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_shard, j): j["tag"] for j in jobs}
        for fut in as_completed(futs):
            tag, elapsed, did_run = fut.result()
            done += 1
            ran += did_run
            wall = time.time() - t_start
            rem = len(jobs) - done
            eta = (wall / ran * rem) if ran > 0 else 0.0
            st = f"{elapsed:.1f}s" if did_run else "cached"
            print(
                f"  [{done:2d}/{len(jobs)}] {tag}: {st} (wall {wall/60:.1f}m, ETA {eta/60:.1f}m)",
                flush=True,
            )

    prefixes = [str(parts_dir / f"t{t}_r{r}") for t in tasks for r in restarts]
    out_prefix = str(out_dir / "al")
    summary = merge_runs(prefixes, out_prefix)
    print(f"\n=== Merged [{spec.name} | {args.method}] -> {out_prefix}_steps.csv ===")
    if not summary.empty:
        max_s = int(summary["step"].max())
        show_s = sorted({0, 5, 10, max_s})
        print(
            summary[summary["step"].isin(show_s)][
                ["strategy", "step", "num_runs", "mean_query_kl", "ci95_lower", "ci95_upper"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()

