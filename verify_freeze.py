"""
verify_freeze.py — Standalone verification script for Experiment B freeze logic.

Confirms that freeze_backbone() correctly sets requires_grad=False on all backbone
modules and requires_grad=True on all SR head/tail modules, without needing to run
a full training session.

Usage:
    python verify_freeze.py

The script is self-contained: it creates a fresh UniModel, applies freeze_backbone,
and checks requires_grad flags. It does not require a trained checkpoint.

To verify that backbone gradients are actually None after a backward pass (optional),
see the commented-out section at the bottom.
"""

import os
import sys
from types import SimpleNamespace

# Ensure the UNiFMIR directory is importable regardless of invocation directory
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
from model.Unimodel import UniModel
from freeze_utils import freeze_backbone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_module_frozen(name, module, expect_frozen):
    """
    Check whether all learnable parameters in `module` have the expected
    requires_grad value. Returns True if the check passes, False otherwise.
    Prints a per-module pass/fail line.
    """
    params = list(module.parameters())
    if not params:
        print(f'    {name}: (no learnable parameters) — SKIP')
        return True  # vacuously correct

    if expect_frozen:
        passed = all(not p.requires_grad for p in params)
        expected_str = 'frozen (requires_grad=False)'
    else:
        passed = all(p.requires_grad for p in params)
        expected_str = 'trainable (requires_grad=True)'

    status = 'PASS' if passed else 'FAIL'
    print(f'    {name}: {status}  [{expected_str}]')
    return passed


# ---------------------------------------------------------------------------
# Main verification
# ---------------------------------------------------------------------------

def main():
    print('=' * 60)
    print('Experiment B — Freeze Verification')
    print('=' * 60)

    # ------------------------------------------------------------------
    # Build a minimal UniModel. UniModel.__init__ sets args.n_resblocks,
    # args.n_feats, and args.inch itself (lines 36-38 of Unimodel.py),
    # so an empty namespace suffices.
    # ------------------------------------------------------------------
    args = SimpleNamespace()
    print('\nInstantiating UniModel (tsk=1, srscale=1)...')
    unimodel = UniModel(args, tsk=1, srscale=1)
    print('UniModel created.\n')

    # Total parameters before freezing
    n_total_before = sum(p.numel() for p in unimodel.parameters())
    n_trainable_before = sum(p.numel() for p in unimodel.parameters() if p.requires_grad)
    print(f'Before freeze:  {n_trainable_before:>10,} / {n_total_before:>10,} params trainable')

    # Apply freeze
    print()
    freeze_backbone(unimodel)
    print()

    n_trainable_after = sum(p.numel() for p in unimodel.parameters() if p.requires_grad)
    print(f'After freeze:   {n_trainable_after:>10,} / {n_total_before:>10,} params trainable\n')

    # ------------------------------------------------------------------
    # Check backbone modules — all should be FROZEN
    # ------------------------------------------------------------------
    all_passed = True
    print('--- Backbone modules (expect frozen) ---')

    backbone_named = [
        ('patch_embed',     unimodel.patch_embed),
        ('patch_unembed',   unimodel.patch_unembed),
        ('pos_drop',        unimodel.pos_drop),
        ('norm',            unimodel.norm),
        ('conv_after_body', unimodel.conv_after_body),
    ]
    for name, module in backbone_named:
        passed = _check_module_frozen(name, module, expect_frozen=True)
        all_passed = all_passed and passed

    print('    layers (RSTB Swin blocks):')
    for i, layer in enumerate(unimodel.layers):
        passed = _check_module_frozen(f'layers[{i}]', layer, expect_frozen=True)
        all_passed = all_passed and passed

    # ------------------------------------------------------------------
    # Check SR head/tail modules — all should be TRAINABLE
    # ------------------------------------------------------------------
    print('\n--- SR head/tail modules (expect trainable) ---')

    sr_head_tail_named = [
        ('conv_firstsr',          unimodel.conv_firstsr),
        ('conv_before_upsample0', unimodel.conv_before_upsample0),
        ('upsamplesr',            unimodel.upsamplesr),
        ('conv_last0',            unimodel.conv_last0),
    ]
    for name, module in sr_head_tail_named:
        passed = _check_module_frozen(name, module, expect_frozen=False)
        all_passed = all_passed and passed

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print('\n' + '=' * 60)
    n_frozen = n_total_before - n_trainable_after
    print(f'  Total parameters:     {n_total_before:>10,}')
    print(f'  Trainable parameters: {n_trainable_after:>10,}')
    print(f'  Frozen parameters:    {n_frozen:>10,}')
    print()
    if all_passed:
        print('  RESULT: ALL CHECKS PASSED')
    else:
        print('  RESULT: SOME CHECKS FAILED — review output above')
    print('=' * 60)

    # ------------------------------------------------------------------
    # Optional: verify gradients are None for backbone after backward pass.
    # Uncomment to run a dummy forward/backward and inspect grad tensors.
    # ------------------------------------------------------------------
    # print('\n--- Optional gradient check (forward/backward pass) ---')
    # unimodel.eval()
    # dummy_input = torch.zeros(1, 1, 64, 64)
    # dummy_input.requires_grad_(False)
    # output = unimodel(dummy_input, tsk=1)
    # loss = output.mean()
    # loss.backward()
    #
    # backbone_param = next(iter(unimodel.layers[0].parameters()))
    # sr_param = unimodel.conv_firstsr.weight
    # print(f'  layers[0] first param grad: {backbone_param.grad}')   # should be None
    # print(f'  conv_firstsr.weight grad:   {sr_param.grad is not None}')  # should be True
    # ------------------------------------------------------------------

    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
