"""Component 3 — per-client fine-tuning of the in-situ synthetic sets (F=200).

Adapts the upstream Zhao et al. gradient-matching DD loop
(``FedQuickDrop/utils/dc-ratio.py``) to refine the already-distilled synthetic
sets, per the paper's Sec. 3.3.2 fine-tuning (its Fig. 5 boosts recovery as F
grows). Two federated-faithful adaptations, both strategy-approved:

  * **Per-client.** Each client refines its own S_i against its own real shard
    D_i (the upstream routine is centralized); no client touches another's
    real data.
  * **Init from the existing S_i.** This is fine-tuning of the in-situ
    synthetic — we seed ``image_syn`` from the affine dataset and run F more DD
    iterations, rather than redistilling from scratch.

Each iteration uses a *fresh* network — the source of DD's generalization —
seeded by iteration index via ``build_deterministic_convnet`` for
reproducibility (vs the upstream's wall-clock-random init). The gradient-
matching block is the one validated in ``provider_client.py``; the synthetic
optimizer stays QuickDrop-faithful (lr_img 0.1, momentum 0.5).

Output: a new affine dataset at ``affine-<env>-<scale>-ft<F>`` in the same
``{users, user_data{uid:{x,y}}, num_samples}`` format. Feed it to the validated
``unlearn_recover.py`` (1 unlearn + 2 recovery) to produce
``provider_finetuned.pt``. Additive; modifies no upstream source.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from utils.fed_utils import get_time, match_loss  # noqa: E402
from vfu_goldgen.deterministic_init import build_deterministic_convnet  # noqa: E402


def finetune_client(real_x, real_y, syn_x, syn_y, *, iterations, lr_img,
                    batch_real, channel, num_classes, im_size, dis_metric, device):
    """Refine one client's synthetic set via F DD iterations against fresh nets."""
    real_x = real_x.to(device)
    real_y = real_y.to(device)
    indices_class = [[] for _ in range(num_classes)]
    for i, lab in enumerate(real_y.tolist()):
        indices_class[lab].append(i)

    def get_images(c, n):
        idx = torch.randperm(len(indices_class[c]), device=device)[:n]
        sel = torch.tensor(indices_class[c], device=device)[idx]
        return real_x[sel]

    # Seed image_syn from the EXISTING in-situ synthetic set (fine-tuning).
    image_syn = syn_x.clone().detach().to(device).requires_grad_(True)
    label_syn = syn_y.to(device)
    present = [c for c in range(num_classes) if (label_syn == c).any().item()]

    optimizer_img = torch.optim.SGD([image_syn], lr=lr_img, momentum=0.5)
    criterion = nn.CrossEntropyLoss().to(device)
    args = SimpleNamespace(device=device, dis_metric=dis_metric)

    for it in range(iterations):
        net = build_deterministic_convnet(
            seed=it, channel=channel, num_classes=num_classes,
            im_size=im_size, device=device,
        )
        net.train()
        net_parameters = list(net.parameters())

        loss = torch.tensor(0.0).to(device)
        for c in present:
            n_real = len(indices_class[c])
            if n_real < 2:           # mirror upstream: skip singleton/empty classes
                continue
            img_real = get_images(c, batch_real if batch_real < n_real else n_real)
            lab_real = torch.ones(img_real.shape[0], device=device, dtype=torch.long) * c
            mask = label_syn == c
            img_syn = image_syn[mask]
            lab_syn = torch.ones(img_syn.shape[0], device=device, dtype=torch.long) * c

            output_real = net(img_real)
            gw_real = torch.autograd.grad(criterion(output_real, lab_real), net_parameters)
            gw_real = [g.detach().clone() for g in gw_real]
            output_syn = net(img_syn)
            gw_syn = torch.autograd.grad(
                criterion(output_syn, lab_syn), net_parameters, create_graph=True
            )
            loss = loss + match_loss(gw_syn, gw_real, args)

        optimizer_img.zero_grad()
        loss.backward()
        optimizer_img.step()

    return image_syn.detach().cpu(), label_syn.detach().cpu()


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-client DD fine-tuning (F iterations)")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--env_root", type=str, default=str(REPO_ROOT / "env"))
    ap.add_argument("--env_seed", type=int, default=42)
    ap.add_argument("--scale", type=float, default=0.01)
    ap.add_argument("--affine", type=str,
                    default=str(REPO_ROOT / "env" / "quickdrop-affine"
                                / "affine-cifar10-seed42-u50-alpha0.3-0.01" / "train" / "train.pt"))
    ap.add_argument("--F", type=int, default=200, help="fine-tuning iterations")
    ap.add_argument("--lr_img", type=float, default=0.1)
    ap.add_argument("--batch_real", type=int, default=256)
    ap.add_argument("--dis_metric", type=str, default="ours")
    ap.add_argument("--smoke", action="store_true",
                    help="few clients x few iterations to validate the path")
    args = ap.parse_args()

    device = args.device
    env = f"cifar10-seed{args.env_seed}-u50-alpha0.3"
    partition_path = Path(args.env_root) / "dilichlet" / "CIFAR10" / env / "train" / "train.pt"

    real = torch.load(partition_path, map_location="cpu", weights_only=False)
    synthetic = torch.load(args.affine, map_location="cpu", weights_only=False)

    # CIFAR-10 ConvNet shape (derive channel/im_size from the synthetic tensors).
    sample = next(iter(synthetic["user_data"].values()))["x"]
    channel, im_size = sample.shape[1], (sample.shape[2], sample.shape[3])
    num_classes = 10

    users = list(synthetic["users"])
    iterations = args.F
    if args.smoke:
        users = users[:3]
        iterations = 5
        print(f"[FINETUNE][SMOKE] {len(users)} clients x {iterations} iters")
    else:
        print(f"[FINETUNE] {len(users)} clients x F={iterations} iters "
              f"(channel={channel} im_size={im_size})")

    out = {"users": [], "user_data": {}, "num_samples": []}
    for n, uid in enumerate(users):
        sx = synthetic["user_data"][uid]["x"]
        sy = synthetic["user_data"][uid]["y"]
        rx = real["user_data"][uid]["x"]
        ry = real["user_data"][uid]["y"]
        ft_x, ft_y = finetune_client(
            rx, ry, sx, sy, iterations=iterations, lr_img=args.lr_img,
            batch_real=args.batch_real, channel=channel, num_classes=num_classes,
            im_size=im_size, dis_metric=args.dis_metric, device=device,
        )
        out["users"].append(uid)
        out["user_data"][uid] = {"x": ft_x, "y": ft_y}
        out["num_samples"].append(len(ft_y))
        if (n + 1) % 10 == 0 or n == len(users) - 1:
            print(f"{get_time()} [FINETUNE] {n + 1}/{len(users)} clients refined")

    # Save to a distinct fine-tuned affine path (mirrors save_affine_dataset format).
    suffix = "smoke" if args.smoke else f"ft{iterations}"
    root = "{}/{}/affine-{}-{}-{}".format(
        args.env_root, "quickdrop-affine", env, args.scale, suffix
    )
    train_root = os.path.join(root, "train")
    os.makedirs(train_root, exist_ok=True)
    save_path = os.path.join(train_root, "train.pt")
    torch.save(out, save_path)
    print(f"{get_time()} [FINETUNE] {len(out['users'])} clients, "
          f"{sum(out['num_samples'])} synthetic -> {save_path}")


if __name__ == "__main__":
    main()
