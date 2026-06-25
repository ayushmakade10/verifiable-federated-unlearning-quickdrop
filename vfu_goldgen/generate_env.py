"""Component 2 — shared environment generation.

Generates the CIFAR-10, 50-client, Dirichlet (alpha=0.3) partition used by
*both* the QuickDrop training run and all 10 gold models. The partition is
written where QuickDrop's ``init_env`` resolves it for
``--strategy dilichlet/CIFAR10``::

    <env_root>/dilichlet/CIFAR10/cifar10-seed<SEED>-u50-alpha0.3/train/train.pt

The partition format matches upstream exactly::

    {"users": ["f_00000", ..., "f_00049"],
     "user_data": {uid: {"x": FloatTensor, "y": LongTensor}},
     "num_samples": [...]}

We reuse upstream's ``dirichlet_split_noniid``/``craft_train`` so the split
is identical in spirit to the shipped u20-alpha0.1 env, only at u50/alpha0.3
with a pinned seed for reproducibility.

``--smoke`` runs the whole path on a tiny synthetic dataset (no CIFAR-10
download) to validate format, determinism, and the directory wiring.

Run from anywhere; the repo root is resolved from this file's location.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── Make the quickdrop package importable regardless of CWD ───────────
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from env_generator.dilichlet_allocator.dilichlet_allocator import (  # noqa: E402
    craft_train,
    dirichlet_split_noniid,
)
from env_generator.preprocessing.baselines_dataloader import load_data  # noqa: E402
from env_generator.utils import setup_seed  # noqa: E402

ENV_SUBPATH = "dilichlet/CIFAR10"  # matches --strategy dilichlet/CIFAR10
NUM_CLIENTS = 50
ALPHA = 0.3
DATASET = "CIFAR10"
EXPECTED_TOTAL = 50_000  # CIFAR-10 train size


def _env_name(seed: int) -> str:
    return f"cifar10-seed{seed}-u{NUM_CLIENTS}-alpha{ALPHA}"


def _build_partition_real(seed: int, data_path: str) -> dict:
    """Build the partition from the real CIFAR-10 training set."""
    setup_seed(seed)
    torch.manual_seed(seed)
    train_data, _test_data, _len_classes = load_data(
        DATASET, root=data_path, download=True, save_pre_data=False
    )
    train_labels = np.array(train_data.targets, dtype=int)
    client_idcs = dirichlet_split_noniid(
        train_labels, alpha=ALPHA, n_clients=NUM_CLIENTS
    )
    return _assemble(train_data, client_idcs)


def _build_partition_smoke(seed: int, per_class: int = 40) -> dict:
    """Build a tiny synthetic CIFAR-shaped partition (no download)."""
    setup_seed(seed)
    torch.manual_seed(seed)
    num_classes = 10
    n = num_classes * per_class

    class _Fake:
        """Minimal dataset: __getitem__ returns (CxHxW tensor, int label)."""

        def __init__(self):
            g = torch.Generator().manual_seed(seed)
            self.data = torch.randn(n, 3, 32, 32, generator=g)
            self.targets = [c for c in range(num_classes) for _ in range(per_class)]

        def __getitem__(self, i):
            return self.data[i], self.targets[i]

        def __len__(self):
            return n

    fake = _Fake()
    train_labels = np.array(fake.targets, dtype=int)
    client_idcs = dirichlet_split_noniid(
        train_labels, alpha=ALPHA, n_clients=NUM_CLIENTS
    )
    return _assemble(fake, client_idcs)


def _assemble(dataset, client_idcs) -> dict:
    """Pack per-client index lists into the upstream partition dict."""
    partition = {"users": [], "user_data": {}, "num_samples": []}
    for i in range(NUM_CLIENTS):
        xs, ys = craft_train(dataset, client_idcs[i])
        uname = f"f_{i:05d}"
        partition["users"].append(uname)
        partition["user_data"][uname] = {
            "x": torch.tensor(xs, dtype=torch.float32),
            "y": torch.tensor(ys, dtype=torch.int64),
        }
        partition["num_samples"].append(
            len([item for sub in client_idcs[i] for item in sub])
        )
    return partition


def _class_histogram(partition: dict, uid: str, num_classes: int = 10) -> list:
    ys = partition["user_data"][uid]["y"].tolist()
    return [int(sum(1 for v in ys if v == c)) for c in range(num_classes)]


def _summarise(partition: dict, smoke: bool) -> None:
    users = partition["users"]
    total = int(sum(partition["num_samples"]))
    print(f"  clients:          {len(users)} (expected {NUM_CLIENTS})")
    print(f"  total samples:    {total}" + ("" if smoke else f" (expected {EXPECTED_TOTAL})"))
    print(f"  target f_00000:   {'PRESENT' if 'f_00000' in users else 'MISSING'}")
    hist = _class_histogram(partition, "f_00000")
    print(f"  f_00000 class histogram (10-number probe basis): {hist}")
    nonempty = sum(1 for n in partition["num_samples"] if n > 0)
    print(f"  non-empty clients: {nonempty}/{len(users)}")
    sizes = partition["num_samples"]
    print(f"  size min/median/max: {min(sizes)}/{int(np.median(sizes))}/{max(sizes)}")


def _save(partition: dict, env_root: Path, seed: int) -> Path:
    env_dir = env_root / ENV_SUBPATH / _env_name(seed)
    train_dir = env_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    out = train_dir / "train.pt"
    torch.save(partition, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="CIFAR-10 u50 alpha0.3 env generator")
    ap.add_argument("--seed", type=int, default=42, help="pinned partition seed")
    ap.add_argument("--data_path", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--env_root", type=str, default=str(REPO_ROOT / "env"))
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic run, no download")
    ap.add_argument(
        "--check-determinism",
        action="store_true",
        help="build twice and assert identical partitions",
    )
    args = ap.parse_args()

    builder = (lambda: _build_partition_smoke(args.seed)) if args.smoke else (
        lambda: _build_partition_real(args.seed, args.data_path)
    )

    print(f"[ENV] building {_env_name(args.seed)} (smoke={args.smoke})")
    partition = builder()
    _summarise(partition, args.smoke)

    if args.check_determinism:
        print("[ENV] determinism check: rebuilding...")
        partition2 = builder()
        same_counts = partition["num_samples"] == partition2["num_samples"]
        same_first = torch.equal(
            partition["user_data"]["f_00000"]["y"],
            partition2["user_data"]["f_00000"]["y"],
        )
        assert same_counts and same_first, "[ENV] NON-DETERMINISTIC partition!"
        print("[ENV] DETERMINISM OK (identical counts + f_00000 labels)")

    out = _save(partition, Path(args.env_root), args.seed)
    print(f"[ENV] saved -> {out}")
    print(f"[ENV] use:  --strategy dilichlet/CIFAR10 "
          f"--env {_env_name(args.seed)} --env_path {args.env_root}")


if __name__ == "__main__":
    main()
