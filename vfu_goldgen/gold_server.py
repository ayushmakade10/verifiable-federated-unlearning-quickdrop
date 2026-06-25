"""Gold-standard client-level retrain server for QuickDrop's framework.

The upstream QuickDrop repo ships only a *class-level* Retrain-Or path
(``server_fednaiveretrain.py`` keeps classes 0-8 and drops class 9); its
client-level Table 4 numbers came from unreleased code. This module adds
the missing client-level honest-retraining reference: a plain FedAvg run
that simply removes the target client (``f_00000``) from the cohort and
trains from scratch on the remaining 49 clients.

Design choices (mirroring the other four methods in the dissertation):
  * Plain ``FedAvgClient`` (honest retraining is standard FedAvg).
  * Sample-count-weighted aggregation (``execute_weighted_update`` +
    ``weighted_aggregate``), matching QuickDrop's own provider path
    (``weighted_global_update``, where ``FedQuickDropClient.weight =
    len(labels)``) and the dissertation's other four methods
    (``aggregation.py``: ``weight = num_samples / total_samples``). A gold
    model must use the same aggregation as the provider it references.
  * ``n = 20`` participants per round (~40%) matching the other methods.
  * The target client is dropped in ``load_train_dataset`` *before*
    ``client_instances`` is built, so it never enters the cohort,
    sampler, or trainset dict.
  * ``all_to_disk`` is a no-op: persistence is handled explicitly by
    ``run_and_save`` in the verification-compatible layout
    (``trial_XX/final_model.pt`` and ``trial_XX/checkpoints/round_RRR.pt``),
    saving *state_dicts* (the verification runner loads with
    ``weights_only=True``), not whole model objects.

This file is additive; it does not modify any upstream source.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from FedAvg.server.server_fedavg import FedAvgServer
from utils.fed_utils import get_time


class GoldRetrainServer(FedAvgServer):
    """FedAvg server that excludes one target client (client-level retrain)."""

    def __init__(self, args, target_client: str = "f_00000"):
        self._target_client = target_client
        super().__init__(args)

    # ── Drop the target client before client_instances are built ──────
    def load_train_dataset(self):
        """Load the partition, then remove the target client from the cohort."""
        super().load_train_dataset()
        if self._target_client not in self.users:
            raise ValueError(
                f"[GOLD] target client {self._target_client!r} not found in "
                f"env users (have {len(self.users)} users: "
                f"{self.users[:3]}...{self.users[-3:]})"
            )
        before = len(self.users)
        self.users = [u for u in self.users if u != self._target_client]
        self.user_trainsets.pop(self._target_client, None)
        print(
            f"{get_time()} [GOLD] Dropped target {self._target_client}: "
            f"{before} -> {len(self.users)} clients"
        )

    # ── Suppress upstream CSV dumping to ../save ──────────────────────
    def all_to_disk(self):  # noqa: D102  (intentional no-op)
        return

    # ── Run FedAvg with checkpointing, save in verification layout ────
    def run_and_save(
        self,
        out_dir: str | Path,
        n: int = 20,
        ckpt_every: int = 10,
        save_ckpts: bool = False,
        resume_every: int = 10,
    ) -> dict:
        """Train for ``communication_round`` rounds and persist outputs.

        Resumable across machine restarts: every ``resume_every`` rounds a
        single ``resume.pt`` (latest only) is written holding the model, the
        round number, the accuracy records, and the full RNG state (Python
        ``random``, NumPy, torch CPU, torch CUDA). On a restart, if
        ``resume.pt`` is present the trial continues from the next round on
        the same deterministic trajectory rather than from round 1. The
        resume file is deleted once ``final_model.pt`` is written.

        Args:
            out_dir: Trial directory (created if absent). Receives
                ``final_model.pt`` and, if ``save_ckpts``, a
                ``checkpoints/`` subdir with ``round_RRR.pt`` files.
            n: Participants sampled per round (``-1`` = all clients).
            ckpt_every: Check 4 trajectory checkpoint cadence (rounds).
            save_ckpts: Whether to emit Check 4 checkpoints for this trial.
            resume_every: Resume-checkpoint cadence in rounds (all trials).

        Returns:
            A small summary dict (final accuracy, rounds, client count).
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = out_dir / "checkpoints"
        if save_ckpts:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        resume_path = out_dir / "resume.pt"

        if n != -1 and n > len(self.users):
            raise ValueError(
                f"[GOLD] requested n={n} participants but only "
                f"{len(self.users)} clients available after dropping target"
            )

        # ── Resume from the last checkpoint if one exists ─────────────
        start_round = 1
        if resume_path.exists():
            try:
                # weights_only=False: this is our own trusted checkpoint and
                # it contains non-tensor objects (NumPy / random RNG state),
                # which PyTorch 2.6's default weights_only=True would reject.
                ckpt = torch.load(
                    resume_path, map_location="cpu", weights_only=False
                )
                self.global_model.load_state_dict(ckpt["model"])
                random.setstate(ckpt["py_rng"])
                np.random.set_state(ckpt["np_rng"])
                torch.set_rng_state(ckpt["torch_rng"])
                if torch.cuda.is_available() and ckpt.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state_all(list(ckpt["cuda_rng"]))
                self.global_model_accuracy_records = ckpt["records"]
                start_round = ckpt["round"] + 1
                print(
                    f"{get_time()} [GOLD] resuming from round {start_round} "
                    f"(checkpoint at round {ckpt['round']})"
                )
            except Exception as exc:  # corrupt/partial file -> start clean
                print(
                    f"{get_time()} [GOLD] resume.pt unreadable ({exc}); "
                    f"starting this trial from round 1"
                )
                start_round = 1

        final_acc = None
        for r in range(start_round, self.communication_round + 1):
            participants = (
                random.sample(self.users, n) if n != -1 else list(self.users)
            )
            self.execute_weighted_update(participants)
            avg_state_dict = self.weighted_aggregate(participants)
            self.update_global_model(avg_state_dict)
            acc, loss = self.test_global_model()
            self.global_model_accuracy_records[r] = (acc, loss)
            final_acc = acc
            if save_ckpts and (r % ckpt_every == 0):
                torch.save(
                    self.global_model.state_dict(),
                    ckpt_dir / f"round_{r:03d}.pt",
                )
            if r % resume_every == 0:
                self._save_resume(resume_path, r)
            print(
                f"{get_time()} [GOLD] round {r}/{self.communication_round} "
                f"acc={acc:.4f} loss={loss:.4f}"
                + ("  [ckpt]" if save_ckpts and r % ckpt_every == 0 else "")
            )

        # If the trial was already complete at resume (loop did not run),
        # recover the final accuracy from the restored records.
        if final_acc is None and self.global_model_accuracy_records:
            last_r = max(self.global_model_accuracy_records)
            final_acc = self.global_model_accuracy_records[last_r][0]

        torch.save(self.global_model.state_dict(), out_dir / "final_model.pt")
        summary = {
            "final_accuracy": final_acc,
            "rounds": self.communication_round,
            "participants_per_round": n,
            "num_clients": len(self.users),
            "target_excluded": self._target_client,
            "checkpoints_saved": save_ckpts,
        }
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        # Trial finished; the resume checkpoint is no longer needed.
        try:
            resume_path.unlink()
        except FileNotFoundError:
            pass
        return summary

    def _save_resume(self, resume_path: Path, round_num: int) -> None:
        """Atomically write the latest resume checkpoint (model + RNG state)."""
        cuda_rng = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        payload = {
            "round": round_num,
            "model": self.global_model.state_dict(),
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": cuda_rng,
            "records": self.global_model_accuracy_records,
        }
        tmp = resume_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, resume_path)  # atomic swap so a crash can't corrupt it

