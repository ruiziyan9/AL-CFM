"""Parallel runner for the exact BGe Oracle active learning evaluation on
Figure 4 (both panels, 10 tasks x 3 restarts, 50 acquisition steps).

Spawns worker processes running `causal_active_learning.integrations.citnp run-oracle`
per (panel, task, restart) shard (skipping finished shards so runs are
resumable), then merges all shards + baselines into:
  - <out_dir>/fig4_a_steps.csv, <out_dir>/fig4_a_summary.csv, ...
  - <out_dir>/fig4_b_steps.csv, <out_dir>/fig4_b_summary.csv, ...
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
from CITNP.datasets.create_mixed_regime_chunks import load_config  # noqa: E402
from CITNP.evaluation.tasks import (  # noqa: E402
    rao_blackwell_graph_prior,
    resolve_graph_prior_samples,
)

PANEL_CONFIGS = {
    "a": str(
        _REPO_ROOT
        / "causal_active_learning/integrations/citnp/configs/abci_figure_4_all_intervenable.yaml"
    ),
    "b": str(
        _REPO_ROOT
        / "causal_active_learning/integrations/citnp/configs/abci_figure_4_treatment_not_intervenable.yaml"
    ),
}


def _run_shard(job: dict) -> tuple[str, float, int]:
    prefix = Path(job["prefix"])
    steps_csv = Path(f"{prefix}_steps.csv")
    meta_json = Path(f"{prefix}_meta.json")
    if steps_csv.is_file() and meta_json.is_file():
        return (job["tag"], 0.0, 0)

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
        "--acquisition_budget",
        str(job["budget"]),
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
        raise RuntimeError(
            f"Shard {job['tag']} failed (exit {proc.returncode}):\n{tail}"
        )
    return (job["tag"], elapsed, 1)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run exact BGe Oracle Fig. 4 active learning in parallel."
    )
    p.add_argument(
        "--data_config",
        default="CITNP/experiments/configs/oracle_d5_iw_a075_sc_filter.yaml",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--panels", default="a,b")
    p.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--restarts", default="0,1,2")
    p.add_argument("--strategies", default="expected_information_gain,random,observational")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--quadrature_points", type=int, default=64)
    p.add_argument("--num_fantasies", type=int, default=64)
    p.add_argument("--final_num_fantasies", type=int, default=256)
    p.add_argument("--num_mc_samples", type=int, default=256)
    p.add_argument("--eval_num_mc_samples", type=int, default=2048)
    p.add_argument("--num_mixture_components", type=int, default=16)
    p.add_argument("--batch_chunk_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4, help="workers on --device")
    p.add_argument(
        "--cpu_workers",
        type=int,
        default=0,
        help="additional CPU-only workers running in parallel with GPU workers",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow_unfiltered_oracle", action="store_true")
    p.add_argument("--graph_prior_cache", default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    gp_cache = args.graph_prior_cache or str(out_dir / "graph_prior_d5.pkl")
    if not Path(gp_cache).is_file():
        print(f"Building Rao-Blackwellized D=5 graph prior -> {gp_cache}...", flush=True)
        cfg = load_config(args.data_config)
        rao_blackwell_graph_prior(
            cfg,
            n=resolve_graph_prior_samples(5, None),
            seed=0,
            num_nodes=5,
            cache_path=gp_cache,
        )

    panels = [s.strip() for s in args.panels.split(",") if s.strip()]
    tasks = [int(s) for s in args.tasks.split(",") if s.strip()]
    restarts = [int(s) for s in args.restarts.split(",") if s.strip()]

    jobs = []
    for panel in panels:
        for t in tasks:
            for r in restarts:
                tag = f"fig4_{panel}_t{t}_r{r}"
                jobs.append(
                    dict(
                        tag=tag,
                        panel=panel,
                        task=t,
                        restart=r,
                        data_config=args.data_config,
                        experiment=PANEL_CONFIGS[panel],
                        graph_prior_cache=gp_cache,
                        seed=args.seed,
                        strategies=args.strategies,
                        budget=args.budget,
                        quadrature_points=args.quadrature_points,
                        num_fantasies=args.num_fantasies,
                        final_num_fantasies=args.final_num_fantasies,
                        num_mc_samples=args.num_mc_samples,
                        eval_num_mc_samples=args.eval_num_mc_samples,
                        num_mixture_components=args.num_mixture_components,
                        batch_chunk_size=args.batch_chunk_size,
                        device=args.device,
                        allow_unfiltered_oracle=args.allow_unfiltered_oracle,
                        prefix=str(parts_dir / tag),
                    )
                )

    total_workers = args.workers + args.cpu_workers
    print(
        f"Launching {len(jobs)} shards with {args.workers} {args.device} workers"
        + (f" + {args.cpu_workers} cpu workers" if args.cpu_workers > 0 else "")
        + f" (strategies={args.strategies}, budget={args.budget}, pts={args.quadrature_points}, "
        f"S={args.num_fantasies}/{args.final_num_fantasies}, M={args.num_mc_samples}, "
        f"K={args.num_mixture_components})...",
        flush=True,
    )
    t_start = time.time()
    done = 0
    ran = 0
    if args.cpu_workers > 0 and args.device != "cpu":
        import queue
        import threading

        q: queue.Queue[dict] = queue.Queue()
        for j in jobs:
            q.put(j)
        lock = threading.Lock()
        errors: list[BaseException] = []

        def worker_loop(dev: str) -> None:
            nonlocal done, ran
            while True:
                if dev == "cpu" and q.qsize() <= args.workers:
                    return
                try:
                    job = q.get_nowait()
                except queue.Empty:
                    return
                j_copy = dict(job, device=dev)
                try:
                    tag, elapsed, did_run = _run_shard(j_copy)
                except BaseException as exc:  # noqa: BLE001
                    with lock:
                        errors.append(exc)
                    return
                with lock:
                    done += 1
                    ran += did_run
                    wall = time.time() - t_start
                    rem = len(jobs) - done
                    eta = (wall / ran * rem) if ran > 0 else 0.0
                    status = f"{elapsed:.1f}s [{dev}]" if did_run else "cached"
                    print(
                        f"  [{done:2d}/{len(jobs)}] {tag}: {status} "
                        f"(wall {wall/60:.1f}m, ETA {eta/60:.1f}m)",
                        flush=True,
                    )

        threads = [
            threading.Thread(target=worker_loop, args=(args.device,), daemon=True)
            for _ in range(args.workers)
        ] + [
            threading.Thread(target=worker_loop, args=("cpu",), daemon=True)
            for _ in range(args.cpu_workers)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            raise errors[0]
    else:
        with ProcessPoolExecutor(max_workers=total_workers) as ex:
            futs = {ex.submit(_run_shard, j): j["tag"] for j in jobs}
            for fut in as_completed(futs):
                tag, elapsed, did_run = fut.result()
                done += 1
                ran += did_run
                wall = time.time() - t_start
                rem = len(jobs) - done
                eta = (wall / ran * rem) if ran > 0 else 0.0
                status = f"{elapsed:.1f}s" if did_run else "cached"
                print(
                    f"  [{done:2d}/{len(jobs)}] {tag}: {status} "
                    f"(wall {wall/60:.1f}m, ETA {eta/60:.1f}m)",
                    flush=True,
                )

    for panel in panels:
        prefixes = [str(parts_dir / f"fig4_{panel}_t{t}_r{r}") for t in tasks for r in restarts]
        out_prefix = str(out_dir / f"fig4_{panel}")
        summary = merge_runs(prefixes, out_prefix)
        print(f"\n=== Merged panel ({panel}) -> {out_prefix}_steps.csv ===")
        if not summary.empty:
            print(
                summary[summary["step"].isin([0, 10, 25, 50])][
                    ["strategy", "step", "num_runs", "mean_query_kl", "ci95_lower", "ci95_upper"]
                ].to_string(index=False)
            )


if __name__ == "__main__":
    main()
