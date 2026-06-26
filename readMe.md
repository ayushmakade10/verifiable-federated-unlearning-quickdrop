# Verifiable Federated Unlearning - QuickDrop (Method 5)

Additive modules for a white-box verification protocol for client-level
federated unlearning, applied to QuickDrop (Dhasade et al., MIDDLEWARE 2024).
This repository contains **only my own contribution**: the `vfu_goldgen/` and
`vfu_provider/` packages. They are designed to drop into a clone of the
upstream QuickDrop repository.

## Setup

1. Clone the upstream QuickDrop repo: https://github.com/sacs-epfl/quickdrop
2. Copy `vfu_goldgen/` and `vfu_provider/` into its root.
3. Run the gold generation, provider training, and unlearn/recover steps from
   those packages.

## Packages

- **vfu_goldgen/**: ConvNet gold-standard model generation (10 honest
  retrainings excluding the target client) and the CIFAR-10 environment setup.
- **vfu_provider/**: the QuickDrop provider - real-data original training with
  in-situ distillation, client-level SGA unlearning + FedAvg recovery, and
  F=200 synthetic fine-tuning, producing the three provider configurations
  (default, extended, finetuned).

## Attribution

The underlying QuickDrop framework is the work of Dhasade et al. and the
SACS-EPFL group: https://github.com/sacs-epfl/quickdrop
