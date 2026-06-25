"""Provider training server: real-data FedAvg + in-situ distillation.

`ProviderServer` subclasses the released `FedQuickDropServer` and adapts it to
produce the Component 3 original artifacts under our standardized world:

  * **All 50 clients, f_00000 INCLUDED.** Unlike the gold server (which drops
    the target), the original is the "with-target" model the unlearning later
    operates on, so no client is dropped.
  * **ProviderClient** replaces the upstream training client, so the model
    trains on real data with the gold's optimizer (momentum 0.9, wd 5e-4) while
    distillation stays faithful — see `provider_client.py`.
  * **Resume-capable** via the same round-level `resume.pt` pattern proven on
    the gold server (with the PyTorch-2.6 `weights_only=False` fix). The resume
    checkpoint additionally stores each client's last-participation synthetic
    set: clients re-distill from a fresh init only when they participate, so a
    pre-checkpoint `{S_i}` is never recomputed and must be restored to keep the
    affine dataset complete.

On completion it writes `original_model.pt`, the per-client synthetic sets via
the inherited `save_affine_dataset()` (the affine dataset, used in Components
4–5), and a `summary.json`. The upstream `all_to_disk` (per-client record dump)
is overridden to a no-op.

The deterministic ConvNet init is performed by the driver (run_provider.py)
before `run_and_save`, mirroring the gold pipeline; on resume the restored model
and RNG state supersede that init.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from FedQuickDrop.server.server_fedquickdrop import FedQuickDropServer
from utils.fed_utils import get_time
from vfu_provider.provider_client import ProviderClient


class ProviderServer(FedQuickDropServer):
    """FedQuickDropServer with gold-optimizer real-data training over all 50 clients."""

    def __init__(self, args):
        # Standardized model optimizer (gold-identical), read by ProviderClient.
        if not hasattr(args, "model_momentum"):
            args.model_momentum = 0.9
        if not hasattr(args, "model_weight_decay"):
            args.model_weight_decay = 5e-4
        super().__init__(args)  # loads full partition + builds FedQuickDropClient
        # Replace with ProviderClient: faithful distillation + real-data SGD training.
        self.client_instances = {
            uid: ProviderClient(
                args, uid, self.device, self.user_trainsets[uid],
                self.dst_test, self.class_testsets,
            )
            for uid in self.users
        }
        print(
            f"{get_time()} [PROVIDER] {len(self.users)} clients (f_00000 INCLUDED), "
            f"model opt momentum={args.model_momentum} wd={args.model_weight_decay}"
        )

    def all_to_disk(self) -> None:
        """No-op: original_model + affine dataset + summary are saved in run_and_save."""
        return None

    def save_affine_dataset(self) -> None:
        """Save per-client synthetic sets, skipping clients that never participated.

        Mirrors the upstream layout (``{env_path}/{affine_path}/affine-{env}-{scale}
        /train/train.pt``) but guards against ``image_syn_train is None`` — which
        the upstream does not. In the full 200-round n=20 run every client
        participates, so nothing is skipped; the guard only matters for the
        reduced ``--smoke`` run, where most clients never distil.
        """
        root = "{}/{}/affine-{}-{}".format(
            self.args.env_path, self.args.affine_path, self.args.env, self.args.scale
        )
        train_root = os.path.join(root, "train")
        os.makedirs(train_root, exist_ok=True)
        train_dataset: dict = {"users": [], "user_data": {}, "num_samples": []}
        skipped = []
        for uid in self.users:
            client = self.client_instances[uid]
            if client.image_syn_train is None:
                skipped.append(uid)
                continue
            train_dataset["users"].append(uid)
            train_dataset["user_data"][uid] = {
                "x": client.image_syn_train,
                "y": client.label_syn_train,
            }
            train_dataset["num_samples"].append(len(client.label_syn_train))
        if skipped:
            print(
                f"{get_time()} [PROVIDER] WARNING: {len(skipped)} clients had no "
                f"synthetic set (never participated) — expected only under --smoke"
            )
        save_path = os.path.join(train_root, "train.pt")
        print(
            f"{get_time()} [PROVIDER] affine dataset: "
            f"{len(train_dataset['users'])} clients -> {save_path}"
        )
        torch.save(train_dataset, save_path)

    def run_and_save(
        self,
        out_dir: str | Path,
        n: int = 20,
        resume_every: int = 10,
    ) -> dict:
        """Train the original for ``communication_round`` rounds and persist outputs.

        Args:
            out_dir: Output directory; receives ``original_model.pt`` and
                ``summary.json``. The affine dataset is written via
                ``save_affine_dataset()`` to the env-derived affine path.
            n: Participants sampled per round (``-1`` = all clients).
            resume_every: Resume-checkpoint cadence in rounds.

        Returns:
            A small summary dict.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resume_path = out_dir / "resume.pt"

        if n != -1 and n > len(self.users):
            raise ValueError(
                f"[PROVIDER] requested n={n} participants but only "
                f"{len(self.users)} clients available"
            )

        # ── Resume from the last checkpoint if one exists ─────────────
        start_round = 1
        if resume_path.exists():
            try:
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
                # Restore each client's last-participation synthetic set.
                for uid, syn in ckpt["synthetic"].items():
                    self.client_instances[uid].image_syn_train = syn["x"].to(self.device)
                    self.client_instances[uid].label_syn_train = syn["y"].to(self.device)
                start_round = ckpt["round"] + 1
                print(
                    f"{get_time()} [PROVIDER] resuming from round {start_round} "
                    f"(checkpoint at round {ckpt['round']})"
                )
            except Exception as exc:  # corrupt/partial file -> start clean
                print(
                    f"{get_time()} [PROVIDER] resume.pt unreadable ({exc}); "
                    f"starting from round 1"
                )
                start_round = 1

        final_acc = None
        for r in range(start_round, self.communication_round + 1):
            participants = (
                random.sample(self.users, n) if n != -1 else list(self.users)
            )
            self.weighted_execute_update_with_affine_dataset(participants)
            avg_state_dict = self.weighted_aggregate(participants)
            self.update_global_model(avg_state_dict)
            acc, loss = self.test_global_model()
            self.global_model_accuracy_records[r] = (acc, loss)
            final_acc = acc
            if r % resume_every == 0:
                self._save_resume(resume_path, r)
            print(
                f"{get_time()} [PROVIDER] round {r}/{self.communication_round} "
                f"acc={acc:.4f} loss={loss:.4f}"
            )

        # If already complete at resume (loop did not run), recover final acc.
        if final_acc is None and self.global_model_accuracy_records:
            last_r = max(self.global_model_accuracy_records)
            final_acc = self.global_model_accuracy_records[last_r][0]

        torch.save(self.global_model.state_dict(), out_dir / "original_model.pt")
        self.save_affine_dataset()
        summary = {
            "final_accuracy": final_acc,
            "rounds": self.communication_round,
            "participants_per_round": n,
            "num_clients": len(self.users),
            "target_included": "f_00000",
            "model_momentum": self.args.model_momentum,
            "model_weight_decay": self.args.model_weight_decay,
            "scale": self.args.scale,
        }
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        # Original finished; the resume checkpoint is no longer needed.
        try:
            resume_path.unlink()
        except FileNotFoundError:
            pass
        return summary

    def _save_resume(self, resume_path: Path, round_num: int) -> None:
        """Atomically write the latest resume checkpoint (model + RNG + synthetic sets)."""
        synthetic = {}
        for uid in self.users:
            client = self.client_instances[uid]
            if client.image_syn_train is not None:
                synthetic[uid] = {
                    "x": client.image_syn_train.detach().cpu(),
                    "y": client.label_syn_train.detach().cpu(),
                }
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
            "synthetic": synthetic,
        }
        tmp = resume_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, resume_path)  # atomic swap so a crash can't corrupt it
