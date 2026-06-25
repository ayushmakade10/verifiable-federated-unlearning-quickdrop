"""Additive package: QuickDrop provider (Component 3 of Phase 4b).

Produces the QuickDrop "provider" artifacts the verification protocol audits:
the original model (real-data trained with in-situ distillation), the per-client
synthetic sets, and the unlearned provider models. No upstream files are
modified; everything here subclasses the released QuickDrop code.
"""
