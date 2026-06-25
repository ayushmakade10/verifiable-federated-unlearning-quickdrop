"""Deterministic ConvNet initialisation for the gold-standard set.

QuickDrop's ``utils.fed_utils.init_model`` reseeds the global RNG from
wall-clock time (``torch.random.manual_seed(int(time.time() * 1000) % 100000)``),
which makes the initial weights non-reproducible even when an FL seed is
fixed. For the gold-standard reference set we need each seed (0-9) to yield
a *reproducible but distinct* initialisation: distinct so the 10 models
span the natural gold-to-gold variance band the calibration is built from,
reproducible so the whole set is regenerable bit-for-bit.

Rather than editing ``init_model`` in place (which would have to be
re-applied after every fresh clone of the upstream repo), this module
provides an additive helper that builds the ConvNet under a fixed seed,
bypassing the wall-clock reseed. The gold runner overwrites
``server.global_model`` with the output of ``build_deterministic_convnet``
immediately after constructing the server.

The ConvNet hyperparameters are read from QuickDrop's own
``get_default_convnet_setting`` so this stays in lockstep with upstream
(width 128, depth 3, ReLU, InstanceNorm, AvgPool).
"""
from __future__ import annotations

from typing import Tuple

import torch

from env_generator.utils import setup_seed
from utils.fed_utils import get_default_convnet_setting
from utils.networks import ConvNet


def build_deterministic_convnet(
    seed: int,
    channel: int,
    num_classes: int,
    im_size: Tuple[int, int],
    device: str,
) -> ConvNet:
    """Build a ConvNet whose initial weights depend only on ``seed``.

    Args:
        seed: FL seed; identical seeds give identical weights, different
            seeds give different weights.
        channel: Input channels (3 for CIFAR-10).
        num_classes: Output classes (10 for CIFAR-10).
        im_size: Input spatial size, e.g. ``(32, 32)``.
        device: Torch device string, e.g. ``"cuda:0"`` or ``"cpu"``.

    Returns:
        A ConvNet on ``device`` with deterministic initialisation.
    """
    setup_seed(seed)
    # Re-assert the torch seed immediately before constructing the module so
    # the parameter init draws from a known RNG state regardless of anything
    # upstream did during server construction.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    net_width, net_depth, net_act, net_norm, net_pooling = get_default_convnet_setting()
    net = ConvNet(
        channel=channel,
        num_classes=num_classes,
        net_width=net_width,
        net_depth=net_depth,
        net_act=net_act,
        net_norm=net_norm,
        net_pooling=net_pooling,
        im_size=im_size,
    ).to(device)
    return net
