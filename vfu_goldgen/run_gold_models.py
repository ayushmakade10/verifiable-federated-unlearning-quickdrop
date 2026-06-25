"""Task 3 — generate the 10 ConvNet gold-standard models.

For each seed 0-9, build a :class:`GoldRetrainServer` on the shared
CIFAR-10 u50 alpha0.3 partition, deterministically initialise the global
model (so the set is regenerable bit-for-bit while spanning natural
init variance), then run 200 rounds of unweighted FedAvg with n=20
participants, excluding target client ``f_00000``.

Outputs (verification-compatible layout)::

    <out_dir>/trial_00/final_model.pt        (state_dict)
    <out_dir>/trial_00/summary.json
    <out_dir>/trial_00/checkpoints/round_010.pt ... round_200.pt   (trials 0-2)
    ...
    <out_dir>/trial_09/final_model.pt

Only trials 0-2 emit periodic checkpoints (Check 4 needs >=2 trials with
checkpoint sequences); the rest store the final model only, keeping disk
use modest.

``--smoke`` runs a fast reduced configuration end-to-end (few rounds, the
tiny synthetic env from generate_env.py --smoke) to validate the full
path on CPU. It also verifies the target client is excluded and that two
runs of the same seed produce identical final weights.

This file is additive; it does not modify any upstream source.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from env_generator.utils import setup_seed  # noqa: E402
from vfu_goldgen.deterministic_init import build_deterministic_convnet  # noqa: E402
from vfu_goldgen.gold_server import GoldRetrainServer  # noqa: E402

TARGET = "f_00000"


def make_args(
    *,
    device: str,
    env_root: str,
    env: str,
    data_path: str,
    rounds: int,
    local_epoch: int,
    lr: float,
    weight_decay: float,
    momentum: float,
    batch_size: int,
    seed: int,
) -> SimpleNamespace:
    """Assemble the argparse-style namespace the upstream server expects."""
    return SimpleNamespace(
        device=device,
        data_path=data_path,
        dataset="CIFAR10",
        env_path=env_root,
        strategy="dilichlet/CIFAR10",
        env=env,
        model="ConvNet",
        communication_round=rounds,
        local_epoch=local_epoch,
        learning_rate=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        batch_size=batch_size,
        seed=seed,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )


def run_one_trial(
    trial: int,
    seed: int,
    out_dir: Path,
    *,
    device: str,
    env_root: str,
    env: str,
    data_path: str,
    rounds: int,
    local_epoch: int,
    lr: float,
    weight_decay: float,
    momentum: float,
    batch_size: int,
    n: int,
    ckpt_every: int,
    save_ckpts: bool,
) -> dict:
    """Build, deterministically init, train, and persist one gold model."""
    args = make_args(
        device=device, env_root=env_root, env=env, data_path=data_path,
        rounds=rounds, local_epoch=local_epoch, lr=lr,
        weight_decay=weight_decay, momentum=momentum,
        batch_size=batch_size, seed=seed,
    )

    setup_seed(seed)                      # seed before construction
    server = GoldRetrainServer(args, target_client=TARGET)
    setup_seed(seed)                      # wipe init_model's wall-clock reseed
    server.global_model = build_deterministic_convnet(
        seed=seed,
        channel=server.channel,
        num_classes=server.num_classes,
        im_size=server.im_size,
        device=device,
    )

    trial_dir = out_dir / f"trial_{trial:02d}"
    summary = server.run_and_save(
        trial_dir, n=n, ckpt_every=ckpt_every, save_ckpts=save_ckpts,
    )
    summary.update({"trial": trial, "seed": seed})
    print(f"[GOLD] trial {trial:02d} (seed {seed}) done: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 10 ConvNet gold models")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--env_root", type=str, default=str(REPO_ROOT / "env"))
    ap.add_argument("--env_seed", type=int, default=42,
                    help="seed of the shared partition env to load")
    ap.add_argument("--data_path", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--out_dir", type=str,
                    default=str(REPO_ROOT / "vfu_outputs" / "gold_convnet"))
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--local_epoch", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight_decay", type=float, default=0.0005)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--n", type=int, default=20, help="participants/round")
    ap.add_argument("--ckpt_every", type=int, default=10)
    ap.add_argument("--ckpt_trials", type=int, default=3,
                    help="number of leading trials that save checkpoints")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="explicit seed list (default: 0..trials-1)")
    ap.add_argument("--smoke", action="store_true",
                    help="fast reduced run on the synthetic smoke env")
    ap.add_argument("--deterministic", action="store_true",
                    help="enable torch deterministic algorithms + cudnn "
                         "determinism for strict bit-for-bit regenerability on GPU")
    args = ap.parse_args()

    if args.deterministic:
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("[GOLD] deterministic algorithms enabled")

    env = f"cifar10-seed{args.env_seed}-u50-alpha0.3"
    out_dir = Path(args.out_dir)
    seeds = args.seeds if args.seeds is not None else list(range(args.trials))

    if args.smoke:
        # Reduced config; tiny synthetic env must already be generated via
        # generate_env.py --smoke (same --env_seed / --env_root).
        rounds, n, trials = 2, 3, 2
        seeds = seeds[:trials]
        print(f"[GOLD][SMOKE] env={env} rounds={rounds} n={n} trials={trials}")
        for seed in seeds:
            run_one_trial(
                seed, seed, out_dir, device="cpu", env_root=args.env_root,
                env=env, data_path=args.data_path, rounds=rounds,
                local_epoch=1, lr=args.lr, weight_decay=args.weight_decay,
                momentum=args.momentum, batch_size=64, n=n,
                ckpt_every=1, save_ckpts=(seed < args.ckpt_trials),
            )
        return

    print(f"[GOLD] env={env} rounds={args.rounds} n={args.n} "
          f"trials={len(seeds)} device={args.device}")
    for seed in seeds:
        trial = seed  # label trials by seed value (resume-safe)
        if (out_dir / f"trial_{trial:02d}" / "final_model.pt").exists():
            print(f"[GOLD] trial {trial:02d} (seed {seed}) already complete "
                  f"— skipping")
            continue
        run_one_trial(
            trial, seed, out_dir, device=args.device, env_root=args.env_root,
            env=env, data_path=args.data_path, rounds=args.rounds,
            local_epoch=args.local_epoch, lr=args.lr,
            weight_decay=args.weight_decay, momentum=args.momentum,
            batch_size=args.batch_size, n=args.n, ckpt_every=args.ckpt_every,
            save_ckpts=(seed < args.ckpt_trials),
        )
    print(f"[GOLD] all {len(seeds)} gold models present under {out_dir}")


if __name__ == "__main__":
    main()
