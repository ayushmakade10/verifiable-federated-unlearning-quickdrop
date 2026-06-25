"""Provider training client: faithful distillation + gold-identical model training.

`ProviderClient` overrides exactly one method of the released
`FedQuickDropClient` — ``local_update_with_affine_dataset`` — to follow the
paper's Algorithm 2 rather than the released code's default:

  * **Distillation block: verbatim.** Per-class gradient matching, synthetic
    initialisation from real samples, and the synthetic-image optimiser
    (``lr_img`` / momentum 0.5 / wd ``args.weight_decay``) are unchanged, so the
    synthetic sets {S_i} are produced exactly as QuickDrop specifies.

  * **Model update: replaced.** The released code (``directly_update=False``)
    trains the model on the *synthetic* data, contradicting Algorithm 2 line 17
    (real-data gradient ∇L_Di). We instead train the model on the *real* shard
    with the gold's optimiser — ``SGD(lr=lr_net, momentum=model_momentum,
    weight_decay=model_weight_decay)``, set to the gold's 0.9 / 5e-4. The
    optimiser is built once per round so momentum accumulates across local
    epochs, identical to the gold's ``weighted_local_update``.

Net effect: the original model trains on real data along the gold's trajectory
(so Check 3's reference frame is valid), while {S_i} are distilled along that
real-data trajectory exactly as Algorithm 2 describes. The model and synthetic
optimisers are decoupled — the model uses ``model_weight_decay`` (5e-4), the
synthetic optimiser keeps ``weight_decay`` (QuickDrop's 0.001).

Note (documented, by design): the distillation consumes RNG (e.g. the
``np.random.permutation`` in ``get_images``), so the provider original shares
the gold's optimiser regime and weight space but is *not* a trajectory-aligned
counterpart to any single gold trial. This is fine for Check 3 (which compares
weight-space direction, not checkpoint velocity); QuickDrop's short unlearning
does not yield a full trajectory for Check 4 in any case.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn

from FedQuickDrop.client.client_fedquickdrop import FedQuickDropClient
from utils.fed_utils import DiffAugment, get_time, match_loss, train_loop


class ProviderClient(FedQuickDropClient):
    """FedQuickDropClient with paper-faithful real-data model training."""

    def local_update_with_affine_dataset(self, local_epoch, model, weighted=False):
        print("{} {}".format(get_time(), "Client {} updates (provider)".format(self.id)))
        per_epoch_accuracy_records: list = []

        # ── download global model ────────────────────────────────────
        self.local_model = copy.deepcopy(model)

        # ── organise the real shard (verbatim from upstream) ─────────
        dst_train = self.trainset
        indices_class = [[] for _ in range(self.args.num_classes)]
        images_all = [torch.unsqueeze(dst_train[i][0], dim=0) for i in range(len(dst_train))]
        labels_all = [dst_train[i][1] for i in range(len(dst_train))]
        for i, lab in enumerate(labels_all):
            indices_class[lab].append(i)
        images_all = torch.cat(images_all, dim=0).to(self.args.device)
        labels_all = torch.tensor(labels_all, dtype=torch.long, device=self.args.device)
        self.weight = len(labels_all) if weighted else 1

        def get_images(c, n):  # random n images from class c
            idx_shuffle = np.random.permutation(indices_class[c])[:n]
            return images_all[idx_shuffle]

        # ── synthetic-set sizing + initialisation (verbatim) ─────────
        ipcs = [
            math.ceil(len(indices_class[c]) * self.args.scale)
            for c in range(self.args.num_classes)
        ]
        print(f"\t{get_time()} initialize {int(sum(ipcs))} synthetic data")
        image_syn = torch.randn(
            size=(sum(ipcs), self.args.channel, self.args.im_size[0], self.args.im_size[1]),
            dtype=torch.float, requires_grad=True, device=self.args.device,
        )
        label_syn = np.concatenate(
            [np.ones(ipcs[c]) * c for c in range(self.args.num_classes) if ipcs[c] != 0]
        )
        label_syn = torch.tensor(
            label_syn, dtype=torch.long, requires_grad=False, device=self.args.device
        ).view(-1)
        if self.args.init == "real":
            for c in range(self.args.num_classes):
                image_syn.data[sum(ipcs[:c]):sum(ipcs[:c + 1])] = get_images(c, ipcs[c]).detach().data

        # ── distillation image optimiser: QuickDrop-faithful (decoupled wd) ──
        optimizer_img = torch.optim.SGD(
            [image_syn], lr=self.args.lr_img, momentum=0.5,
            weight_decay=self.args.weight_decay,
        )
        optimizer_img.zero_grad()
        criterion = nn.CrossEntropyLoss().to(self.args.device)
        net_parameters = list(self.local_model.parameters())
        self.args.dc_aug_param = None

        # ── model optimiser: gold-identical, built ONCE so momentum accumulates ──
        optimizer_model = torch.optim.SGD(
            self.local_model.parameters(),
            lr=self.args.lr_net,
            momentum=self.args.model_momentum,
            weight_decay=self.args.model_weight_decay,
        )

        for _ol in range(local_epoch):
            # ===== distillation block: VERBATIM from upstream =====
            BN_flag = False
            BNSizePC = 16
            for module in self.local_model.modules():
                if "BatchNorm" in module._get_name():
                    BN_flag = True
            if BN_flag:
                img_real = torch.cat(
                    [get_images(c, BNSizePC) for c in range(self.args.num_classes)], dim=0
                )
                self.local_model.train()
                self.local_model(img_real)
                for module in self.local_model.modules():
                    if "BatchNorm" in module._get_name():
                        module.eval()

            loss = torch.tensor(0.0).to(self.args.device)
            for c in range(self.args.num_classes):
                if ipcs[c] == 0:
                    continue
                if ipcs[c] == 1 and len(indices_class[c]) == 1:
                    continue
                img_real = get_images(
                    c, self.args.batch_real if self.args.batch_real >= ipcs[c] else ipcs[c]
                )
                lab_real = torch.ones((img_real.shape[0],), device=self.args.device, dtype=torch.long) * c
                img_syn = image_syn[sum(ipcs[:c]): sum(ipcs[:c + 1])].reshape(
                    (ipcs[c], self.args.channel, self.args.im_size[0], self.args.im_size[1])
                )
                lab_syn = torch.ones((ipcs[c],), device=self.args.device, dtype=torch.long) * c
                if self.args.dsa:
                    seed = int(time.time() * 1000) % 100000
                    img_real = DiffAugment(img_real, self.args.dsa_strategy, seed=seed, param=self.args.dsa_param)
                    img_syn = DiffAugment(img_syn, self.args.dsa_strategy, seed=seed, param=self.args.dsa_param)
                output_real = self.local_model(img_real)
                loss_real = criterion(output_real, lab_real)
                gw_real = torch.autograd.grad(loss_real, net_parameters)
                gw_real = list((_.detach().clone() for _ in gw_real))
                output_syn = self.local_model(img_syn)
                loss_syn = criterion(output_syn, lab_syn)
                gw_syn = torch.autograd.grad(loss_syn, net_parameters, create_graph=True, retain_graph=True)
                loss += match_loss(gw_syn, gw_real, self.args)

            optimizer_img.zero_grad()
            loss.backward()
            optimizer_img.step()

            image_syn_train = copy.deepcopy(image_syn.detach())
            label_syn_train = copy.deepcopy(label_syn.detach())
            self.image_syn_train = image_syn_train
            self.label_syn_train = label_syn_train
            # ===== end distillation block =====

            # ===== model update: gold-identical real-data SGD (replaces upstream) =====
            n_samples = train_loop(
                self.device, self.train_dataloader, self.local_model, criterion, optimizer_model
            )
            self.weight = n_samples if weighted else 1

        # Records kept minimal: the per-epoch test eval is dropped (logging only);
        # the server's per-round test_global_model tracks accuracy. The empty
        # per-epoch list preserves the parent's list-of-lists structure.
        self.accuracy_records.append(per_epoch_accuracy_records)
        print("{} {}".format(
            get_time(),
            "Client {} completes provider update: weight {}".format(self.id, self.weight),
        ))
