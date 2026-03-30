"""
freeze_utils.py — Freeze/unfreeze helpers for the UniFMIR (Uni-SwinIR) shared backbone.

The UniModel architecture has a single shared Swin Transformer backbone used across
all microscopy restoration tasks, plus task-specific head and tail layers for each task.
These utilities support selective freezing of the backbone to enable conservative
fine-tuning strategies (e.g. Experiment B) where only SR-specific layers are updated.

Usage:
    from freeze_utils import freeze_backbone, unfreeze_backbone
    freeze_backbone(_model.model)   # _model is model.Model; .model gives UniModel
    unfreeze_backbone(_model.model) # restore all params for Experiment C or ablation
"""


def freeze_backbone(unimodel):
    """
    Freeze all shared backbone parameters in a UniModel instance.

    Sets requires_grad=False on the following modules:
        - patch_embed       : patch embedding (PatchEmbed)
        - patch_unembed     : patch un-embedding (PatchUnEmbed)
        - pos_drop          : positional dropout (nn.Dropout, no learnable params)
        - norm              : final layer norm (nn.LayerNorm)
        - conv_after_body   : post-backbone residual conv (nn.Conv2d)
        - layers            : ModuleList of 3 RSTB Swin Transformer blocks

    Leaves requires_grad=True on all SR head/tail modules:
        - conv_firstsr            : SR input projection conv
        - conv_before_upsample0   : pre-upsample feature reduction conv
        - upsamplesr              : SR upsampler (scale-dependent; identity at scale=1)
        - conv_last0              : SR output conv

    Args:
        unimodel: a UniModel instance. When using model.Model, access it as _model.model.

    Timing constraint:
        Call this AFTER model.Model(...) returns — pretrained weights are loaded inside
        Model.__init__ via self.load(). Call BEFORE Trainer(...) is created — Trainer
        builds the optimizer via utility.make_optimizer(), which filters by requires_grad.
        Freezing after optimizer creation would leave backbone params in the optimizer's
        parameter groups, wasting memory and compute.
    """
    # --- Step 1: Freeze ALL parameters in the entire model ---
    # UniModel has many task-specific heads (denoise, iso, projection, 2D→3D, SR).
    # Freezing only the Swin backbone leaves all other task heads trainable (~96M params).
    # Instead, freeze everything first and then selectively unfreeze only the SR layers.
    for param in unimodel.parameters():
        param.requires_grad = False

    # --- Step 2: Unfreeze only the SR-specific head and tail ---
    sr_modules = [
        unimodel.conv_firstsr,          # SR input conv
        unimodel.conv_before_upsample0, # pre-upsample feature conv
        unimodel.upsamplesr,            # SR upsampler
        unimodel.conv_last0,            # SR output conv
    ]
    for module in sr_modules:
        for param in module.parameters():
            param.requires_grad = True

    n_trainable = sum(p.numel() for p in unimodel.parameters() if p.requires_grad)
    print(
        f'[freeze_backbone] Frozen all except SR head/tail. '
        f'Trainable parameters: {n_trainable:,} '
        f'(expected ~27,141 for SR task with scale=1)'
    )


def unfreeze_backbone(unimodel):
    """
    Unfreeze all parameters in a UniModel instance.

    Restores requires_grad=True for every parameter in the model, including
    all backbone modules that freeze_backbone() froze. Intended for Experiment C
    (progressive or full unfreezing) and ablation studies.

    Args:
        unimodel: a UniModel instance. When using model.Model, access it as _model.model.

    Note:
        If called mid-training after an optimizer has already been created, the unfrozen
        parameters will NOT be in the optimizer's parameter groups (the optimizer was
        built with requires_grad at that time). To update the optimizer you would need
        to recreate it or manually add the newly unfrozen parameter groups.
        For Experiment C, unfreeze BEFORE Trainer creation to avoid this issue.
    """
    for param in unimodel.parameters():
        param.requires_grad = True

    n_trainable = sum(p.numel() for p in unimodel.parameters() if p.requires_grad)
    print(
        f'[unfreeze_backbone] All parameters unfrozen. '
        f'Trainable parameters: {n_trainable:,}'
    )
