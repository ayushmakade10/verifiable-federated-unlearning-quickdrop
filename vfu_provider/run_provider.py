"""Component 3 driver — train the QuickDrop provider original + distill {S_i}.

Builds a :class:`ProviderServer` on the shared seed-42 50-client alpha0.3
partition (f_00000 INCLUDED), deterministically initialises the global ConvNet
with a canonical original seed, then runs 200 rounds of weighted FedAvg with
n=20 participants. The model trains on real data with the gold's optimizer
(momentum 0.9, wd 5e-4); QuickDrop's distillation runs in situ producing the
per-client synthetic sets.

Outputs::

    <out_dir>/original_model.pt        (state_dict, the with-target model)
    <out_dir>/summary.json
    <env>/quickdrop-affine/affine-<env>-<scale>/train/train.pt   ({S_i})

Re-running is safe: if ``original_model.pt`` already exists the run is skipped;
otherwise an interrupted run resumes from ``resume.pt`` (round-level).

``--smoke`` runs a fast reduced configuration on the *real* partition (few
rounds, few participants) to validate the full distill+train+save path before
the long GPU run. It uses the real env (no separate smoke env), avoiding the
partition-overwrite hazard seen in gold generation.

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
from vfu_provider.provider_server import ProviderServer  # noqa: E402


def make_args(
    *,
    device: str,
    env_root: str,
    env: str,
    data_path: str,
    rounds: int,
    local_epoch: int,
    batch_size: int,
    scale: float,
    seed: int,
) -> SimpleNamespace:
    """Assemble the namespace the upstream QuickDrop server/client expect.

    Optimizer decoupling (deliberate): ``weight_decay`` (0.001) drives the
    distillation image optimizer at QuickDrop's faithful value, while
    ``model_weight_decay`` (5e-4) and ``model_momentum`` (0.9) drive the
    real-data model optimizer at the gold's values.
    """
    return SimpleNamespace(
        # --- environment / loader ---
        device=device,
        data_path=data_path,
        dataset="CIFAR10",
        env_path=env_root,
        strategy="dilichlet/CIFAR10",
        env=env,
        model="ConvNet",
        communication_round=rounds,
        local_epoch=local_epoch,
        batch_size=batch_size,
        seed=seed,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        # --- base FL optimizer (vestigial here; model uses model_* below) ---
        learning_rate=0.01,
        weight_decay=0.001,          # QuickDrop-faithful: distillation image optimizer
        momentum=0.9,
        # --- standardized model optimizer (gold-identical), read by ProviderClient ---
        model_momentum=0.9,
        model_weight_decay=5e-4,
        # --- QuickDrop distillation params ---
        method="DC",
        lr_img=0.1,
        lr_net=0.01,
        batch_real=256,
        batch_train=256,
        init="real",
        dsa_strategy="None",
        dis_metric="ours",
        scale=scale,
        directly_update=False,       # unused by ProviderClient (real-data training)
        affine_path="quickdrop-affine",
        # --- forgetting params (unused during original training) ---
        forgetting_epoch=0,
        forgetting_rate=0.0,
    )


def run_provider(
    out_dir: Path,
    *,
    device: str,
    env_root: str,
    env: str,
    data_path: str,
    rounds: int,
    local_epoch: int,
    batch_size: int,
    scale: float,
    n: int,
    seed: int,
) -> dict:
    """Build, deterministically init, train, and persist the provider original."""
    args = make_args(
        device=device, env_root=env_root, env=env, data_path=data_path,
        rounds=rounds, local_epoch=local_epoch, batch_size=batch_size,
        scale=scale, seed=seed,
    )

    setup_seed(seed)                      # seed before construction
    server = ProviderServer(args)
    setup_seed(seed)                      # wipe init_model's wall-clock reseed
    server.global_model = build_deterministic_convnet(
        seed=seed,
        channel=server.channel,
        num_classes=server.num_classes,
        im_size=server.im_size,
        device=device,
    )

    summary = server.run_and_save(out_dir, n=n)
    summary.update({"seed": seed})
    print(f"[PROVIDER] original done: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train QuickDrop provider original")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--env_root", type=str, default=str(REPO_ROOT / "env"))
    ap.add_argument("--env_seed", type=int, default=42,
                    help="seed of the shared partition env to load")
    ap.add_argument("--data_path", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--out_dir", type=str,
                    default=str(REPO_ROOT / "vfu_outputs" / "provider"))
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--local_epoch", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--scale", type=float, default=0.01,
                    help="synthetic ratio (s=100 -> 0.01)")
    ap.add_argument("--n", type=int, default=20, help="participants per round")
    ap.add_argument("--seed", type=int, default=42,
                    help="canonical original seed (distinct from gold seeds 0-9)")
    ap.add_argument("--deterministic", action="store_true",
                    help="enable torch deterministic algorithms + cudnn determinism")
    ap.add_argument("--smoke", action="store_true",
                    help="fast reduced run on the real partition to validate the path")
    args = ap.parse_args()

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("[PROVIDER] deterministic algorithms enabled")

    env = f"cifar10-seed{args.env_seed}-u50-alpha0.3"
    out_dir = Path(args.smoke and str(REPO_ROOT / "vfu_outputs" / "_provider_smoke")
                   or args.out_dir)

    if (out_dir / "original_model.pt").exists():
        print(f"[PROVIDER] {out_dir / 'original_model.pt'} already exists — skipping")
        return

    if args.smoke:
        print(f"[PROVIDER][SMOKE] env={env} rounds=2 n=3 local_epoch=1")
        run_provider(
            out_dir, device=args.device, env_root=args.env_root, env=env,
            data_path=args.data_path, rounds=2, local_epoch=1,
            batch_size=args.batch_size, scale=args.scale, n=3, seed=args.seed,
        )
        return

    print(f"[PROVIDER] env={env} rounds={args.rounds} n={args.n} "
          f"device={args.device} seed={args.seed}")
    run_provider(
        out_dir, device=args.device, env_root=args.env_root, env=env,
        data_path=args.data_path, rounds=args.rounds,
        local_epoch=args.local_epoch, batch_size=args.batch_size,
        scale=args.scale, n=args.n, seed=args.seed,
    )


if __name__ == "__main__":
    main()
