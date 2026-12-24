"""
Training monitors for the mixed-context model.

- TrainStatsCallback: every `every` steps, logs the window's mean loss, mean /
  max gradient norm before clipping, fraction of clipped steps, learning rate,
  steps per second and the fraction of wall time spent waiting for data to
  `train_stats.csv` (and W&B when active).
- ValStatsCallback: on every validation pass, appends `step, epoch, val_loss`
  (and the one-off `oracle_val_loss` baseline when available) to `val_stats.csv`
  and logs `val/oracle_val_loss` to W&B so it renders as a horizontal reference
  line on the validation loss curve.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from CITNP.trainer.callbacks import Callback

try:
    import wandb
except ImportError:  # pragma: no cover
    wandb = None


def _log_row(row: dict, path: Path, step: int) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", *row])
        if new:
            w.writeheader()
        w.writerow({"step": step, **row})
    if wandb is not None and wandb.run is not None:
        wandb.log(row, step=step)


# --------------------------------------------------------------------------- #
# Training statistics
# --------------------------------------------------------------------------- #
class TrainStatsCallback(Callback):
    """Needs MixedContextTrainer.train_step to return "grad_norm"."""

    def __init__(self, every: int, clip_val: float | None):
        self.every = every
        self.clip_val = clip_val

    def _reset(self):
        self.losses, self.norms = [], []
        self.wait = 0.0
        self.t_window = time.perf_counter()
        self.val_time = 0.0
        self.val_counted = 0.0
        self.skipped = 0.0

    def on_validation_begin(self, trainer):
        self.t_val = time.perf_counter()

    def on_validation_end(self, trainer, validation_logs):
        self.val_time += time.perf_counter() - self.t_val

    def on_train_begin(self, trainer):
        self.path = Path(trainer.loggingconfig.save_dir) / "train_stats.csv"
        self._reset()
        self.t_last_end = time.perf_counter()

    def on_batch_begin(self, trainer, batch_idx):
        # Time since the last step ended, minus validation run in between,
        # is time spent waiting for the DataLoader (plus other callbacks).
        self.wait += time.perf_counter() - self.t_last_end
        self.wait -= self.val_time - self.val_counted
        self.val_counted = self.val_time

    def on_batch_end(self, trainer, batch_idx, batch_logs):
        self.losses.append(batch_logs["loss"])
        self.norms.append(batch_logs.get("grad_norm", float("nan")))
        if trainer.global_step % self.every == 0:
            elapsed = time.perf_counter() - self.t_window
            norms = np.array(self.norms)
            row = {
                "train/loss_mean": float(np.nanmean(self.losses)),
                "train/grad_norm_mean": float(np.nanmean(norms)),
                "train/grad_norm_max": float(np.nanmax(norms)),
                "train/clip_frac": (
                    float(np.mean(norms > self.clip_val))
                    if self.clip_val
                    else 0.0
                ),
                "train/lr": float(trainer.optimizer.param_groups[0]["lr"]),
                "train/steps_per_sec": len(self.losses) / elapsed,
                "train/data_wait_frac": self.wait / elapsed,
                "train/val_frac": self.val_time / elapsed,
                "train/skipped": self.skipped,
            }
            _log_row(row, self.path, trainer.global_step)
            self._reset()
        self.t_last_end = time.perf_counter()
        self.skipped += batch_logs.get("skipped", 0.0)


# --------------------------------------------------------------------------- #
# Validation loss & one-off BGe oracle reference point
# --------------------------------------------------------------------------- #
class ValStatsCallback(Callback):
    """Records `val_loss` per validation pass to `val_stats.csv` and, when a
    one-off `oracle_val.json` baseline is given, logs `val/oracle_val_loss`
    once at the final step (as a single reference point in W&B and
    `oracle_val.json` in the run directory)."""

    def __init__(self, oracle_val_path: str | Path | None = None):
        self.oracle_val_path = (
            Path(oracle_val_path) if oracle_val_path is not None else None
        )
        self.oracle_val_loss: float | None = None
        self.last_val_loss: float | None = None

    def on_train_begin(self, trainer):
        save_dir = Path(trainer.loggingconfig.save_dir)
        self.path = save_dir / "val_stats.csv"
        src = self.oracle_val_path or (save_dir / "oracle_val.json")
        if src.is_file():
            data = json.loads(src.read_text())
            if "oracle_val_loss" in data:
                self.oracle_val_loss = float(data["oracle_val_loss"])
                dest = save_dir / "oracle_val.json"
                if src.resolve() != dest.resolve():
                    dest.write_text(json.dumps(data, indent=2) + "\n")
                print(
                    f"[val-oracle] one-off BGe val_loss = "
                    f"{self.oracle_val_loss:.4f} (from {src})"
                )

    def on_validation_end(self, trainer, validation_logs):
        val_loss = validation_logs.get("val_loss")
        if val_loss is None:
            return
        self.last_val_loss = float(val_loss)
        row = {
            "epoch": int(trainer.current_epoch),
            "val_loss": self.last_val_loss,
        }
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["step", *row])
            if new:
                w.writeheader()
            w.writerow({"step": int(trainer.global_step), **row})

    def on_train_end(self, trainer):
        if self.oracle_val_loss is None:
            return
        if wandb is not None and wandb.run is not None:
            log_data = {"val/oracle_val_loss": self.oracle_val_loss}
            if self.last_val_loss is not None:
                log_data["val/oracle_val_gap"] = (
                    self.last_val_loss - self.oracle_val_loss
                )
            wandb.log(log_data, step=int(trainer.global_step))
            wandb.run.summary["val/oracle_val_loss"] = self.oracle_val_loss
