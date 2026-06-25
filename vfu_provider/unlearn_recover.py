"""Component 3 — client-level SGA unlearn + weighted FedAvg recovery.

Extracts QuickDrop's unlearning math into our framework (per the approved
FedOSD-style approach) rather than driving the class-level upstream:

  * **Unlearn (f_00000 only).** Faithful SGA via reflection: save theta0, run
    ``forgetting_epoch`` of gradient *descent* on the target client's full
    synthetic set S_0 at ``unlearn_lr`` (no momentum, as upstream), then set
    ``theta_unlearn = theta0 + (theta0 - theta_desc)`` per parameter — which is
    the ascent ``theta0 + eta*grad``. Done in memory (the upstream uses a
    fragile temp-file save/load).

  * **Recovery.** Weighted FedAvg over the retain clients {f_00001..f_00049}
    (target excluded, per paper Sec. 3.4) training on their synthetic sets, at
    the gold's optimizer (momentum 0.9, wd 5e-4) and the paper's recovery lr
    (0.01), local_epoch 5, weighted by synthetic-set size, for K rounds.

Default invocation produces ``provider_default.pt`` (K=2) and
``provider_extended.pt`` (K=5) from the shared unlearned model on the original
affine dataset. The finetuned config reuses this module pointed at the
fine-tuned affine dataset with K=2.

Reports CIFAR-10 test accuracy of the original, the unlearned (pre-recovery),
and each recovered model as a sanity trace. Additive; modifies no upstream
source.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from utils.fed_utils import get_dataset, test_loop  # noqa: E402
from vfu_goldgen.deterministic_init import build_deterministic_convnet  # noqa: E402

TARGET = "f_00000"


def build_convnet(channel, num_classes, im_size, device):
    """A ConvNet instance to load state into (init seed irrelevant; overwritten)."""
    return build_deterministic_convnet(
        seed=0, channel=channel, num_classes=num_classes,
        im_size=im_size, device=device,
    )


def make_loader(x, y, batch_size, shuffle):
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def sga_unlearn(model, forget_x, forget_y, *, lr, epochs, weight_decay,
                batch_size, device):
    """Faithful SGA reflection on the forget set, in memory. Returns theta_unlearn."""
    theta0 = copy.deepcopy(model.state_dict())
    loader = make_loader(forget_x.to(device), forget_y.to(device), batch_size, True)
    # No momentum: matches the upstream SGA optimizer (forgetting step).
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fc = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss_fc(model(xb), yb).backward()
            optimizer.step()
    theta_desc = model.state_dict()
    theta_unlearn = {
        k: theta0[k] + (theta0[k] - theta_desc[k]) for k in theta0
    }
    return theta_unlearn


def weighted_recover(model, synthetic, retain_uids, *, lr, momentum,
                     weight_decay, local_epoch, rounds, batch_size, device):
    """Weighted FedAvg over retain clients' synthetic sets for ``rounds`` rounds."""
    loss_fc = nn.CrossEntropyLoss()
    local = copy.deepcopy(model)
    for _r in range(rounds):
        global_sd = copy.deepcopy(model.state_dict())
        states, weights = [], []
        for uid in retain_uids:
            x = synthetic["user_data"][uid]["x"].to(device)
            y = synthetic["user_data"][uid]["y"].to(device)
            local.load_state_dict(global_sd)
            optimizer = torch.optim.SGD(
                local.parameters(), lr=lr, momentum=momentum,
                weight_decay=weight_decay,
            )
            loader = make_loader(x, y, batch_size, True)
            local.train()
            for _ in range(local_epoch):
                for xb, yb in loader:
                    optimizer.zero_grad()
                    loss_fc(local(xb), yb).backward()
                    optimizer.step()
            states.append(copy.deepcopy(local.state_dict()))
            weights.append(len(y))
        total = float(sum(weights))
        agg = {}
        for k in global_sd:
            if global_sd[k].is_floating_point():
                agg[k] = sum(
                    (w / total) * states[i][k] for i, w in enumerate(weights)
                )
            else:
                agg[k] = global_sd[k]  # integer buffers: not averaged
        model.load_state_dict(agg)
    return model


def evaluate(model, test_loader, device):
    acc, loss = test_loop(device, test_loader, model, nn.CrossEntropyLoss())
    return float(acc), float(loss)


def main() -> None:
    ap = argparse.ArgumentParser(description="QuickDrop client-level unlearn+recover")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--data_path", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--original", type=str,
                    default=str(REPO_ROOT / "vfu_outputs" / "provider" / "original_model.pt"))
    ap.add_argument("--affine", type=str,
                    default=str(REPO_ROOT / "env" / "quickdrop-affine"
                                / "affine-cifar10-seed42-u50-alpha0.3-0.01" / "train" / "train.pt"))
    ap.add_argument("--out_dir", type=str,
                    default=str(REPO_ROOT / "vfu_outputs" / "provider"))
    ap.add_argument("--recover_rounds", type=str, default="2,5",
                    help="comma list of K values")
    ap.add_argument("--names", type=str, default="default,extended",
                    help="comma list of config names matching --recover_rounds")
    ap.add_argument("--unlearn_lr", type=float, default=0.02)
    ap.add_argument("--unlearn_epochs", type=int, default=1)
    ap.add_argument("--recover_lr", type=float, default=0.01)
    ap.add_argument("--recover_momentum", type=float, default=0.9)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--local_epoch", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    rounds_list = [int(r) for r in args.recover_rounds.split(",")]
    names_list = args.names.split(",")
    assert len(rounds_list) == len(names_list), "rounds/names length mismatch"

    device = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CIFAR-10 test set (same source as gold/original eval).
    channel, im_size, num_classes, _, _, _, _, dst_test = get_dataset(
        "CIFAR10", args.data_path
    )
    test_loader = DataLoader(dst_test, batch_size=256, shuffle=False)

    # Load original (state_dict) + synthetic affine dataset.
    model = build_convnet(channel, num_classes, im_size, device)
    model.load_state_dict(torch.load(args.original, map_location=device, weights_only=True))
    synthetic = torch.load(args.affine, map_location="cpu", weights_only=False)
    retain_uids = [u for u in synthetic["users"] if u != TARGET]
    if TARGET not in synthetic["users"]:
        raise ValueError(f"target {TARGET} not in affine dataset users")

    orig_acc, _ = evaluate(model, test_loader, device)
    print(f"[UNLEARN] original acc={orig_acc:.4f}  retain clients={len(retain_uids)}")

    # ── Unlearn once (shared across configs on this affine set) ──────
    fx = synthetic["user_data"][TARGET]["x"]
    fy = synthetic["user_data"][TARGET]["y"]
    theta_unlearn = sga_unlearn(
        model, fx, fy, lr=args.unlearn_lr, epochs=args.unlearn_epochs,
        weight_decay=args.weight_decay, batch_size=args.batch_size, device=device,
    )
    model.load_state_dict(theta_unlearn)
    unlearned_acc, _ = evaluate(model, test_loader, device)
    print(f"[UNLEARN] after SGA on {TARGET} (|S_0|={len(fy)}): acc={unlearned_acc:.4f}")

    # ── Recover for each config (each starts fresh from theta_unlearn) ──
    for k, name in zip(rounds_list, names_list):
        rec = build_convnet(channel, num_classes, im_size, device)
        rec.load_state_dict(theta_unlearn)
        weighted_recover(
            rec, synthetic, retain_uids, lr=args.recover_lr,
            momentum=args.recover_momentum, weight_decay=args.weight_decay,
            local_epoch=args.local_epoch, rounds=k, batch_size=args.batch_size,
            device=device,
        )
        rec_acc, _ = evaluate(rec, test_loader, device)
        out_path = out_dir / f"provider_{name}.pt"
        torch.save(rec.state_dict(), out_path)
        summary = {
            "config": name,
            "unlearn_rounds": args.unlearn_epochs,
            "recover_rounds": k,
            "unlearn_lr": args.unlearn_lr,
            "recover_lr": args.recover_lr,
            "recover_momentum": args.recover_momentum,
            "weight_decay": args.weight_decay,
            "target": TARGET,
            "original_acc": round(orig_acc, 4),
            "unlearned_acc": round(unlearned_acc, 4),
            "recovered_acc": round(rec_acc, 4),
            "affine": str(args.affine),
        }
        with open(out_dir / f"provider_{name}_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[UNLEARN] {name}: recover K={k} -> acc={rec_acc:.4f}  saved {out_path.name}")


if __name__ == "__main__":
    main()
