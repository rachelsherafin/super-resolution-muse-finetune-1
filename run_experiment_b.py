"""
run_experiment_b.py — Experiment B: Frozen Backbone Fine-tuning for UniFMIR (Uni-SwinIR)

WHAT IS EXPERIMENT B?
    The most conservative fine-tuning strategy. The entire shared Swin Transformer
    backbone is frozen (requires_grad=False) and only the SR-specific head and tail
    layers are updated during training.

WHAT IS FROZEN?
    All backbone modules (combined ~28M parameters):
        - patch_embed, patch_unembed    : patch embedding / un-embedding
        - pos_drop                      : positional dropout (no learnable params)
        - norm                          : final layer norm
        - conv_after_body               : post-backbone residual conv
        - layers[0..2]                  : 3 RSTB Swin Transformer blocks

WHAT IS TRAINABLE?
    SR-specific head and tail only (~27K parameters):
        - conv_firstsr            : SR input projection conv     (~900 params)
        - conv_before_upsample0   : pre-upsample feature conv    (~25,952 params)
        - upsamplesr              : SR upsampler (identity at scale=1, ~0 params)
        - conv_last0              : SR output conv               (~289 params)

HYPERPARAMETER CHOICES AND JUSTIFICATION:
    lr     = 3e-4   Linear scaling rule from 1e-4: new_lr = 1e-4 × (32/4) = 8e-4.
                    Conservative middle ground of 3e-4 chosen for fine-tuning safety.
    batch  = 16     A6000 has 49GB VRAM; batch=4 used only 1.7GB (3.5%). Batch=32
                    uses ~14GB and pushes GPU utilization from 61% to ~90%.
    epochs = 50    With batch=32, each epoch covers 8× more gradient steps than
                    batch=4 at 300 epochs — equivalent total coverage in fewer epochs.
    decay  = '75'   LR halved at epoch 75 (half of total 150), matching the
                    half-total-epochs milestone pattern. gamma=0.5 (default) applied.
    save   = 'Uni-SwinIR{testset}_expB/'
                    Separate experiment directory, isolated from baseline results.
    loss   = '1*L1' Unchanged from the base SR task specification.

ARCHITECTURE NOTE (model.Model vs epochall/dataper):
    mainUni.py calls model.Model(args, checkpoint, unimodel, epochall=-1, dataper=1.0, rp=rp).
    However, model/__init__.py line 11 defines __init__(self, args, ckp, srmodel=None, rp='.')
    without epochall or dataper parameters. These kwargs are replicated here exactly
    as they appear in the original train() to maintain identical runtime behaviour.

HOW TO RUN:
    python run_experiment_b.py
"""

import os
import sys

# Ensure the UNiFMIR directory is on sys.path regardless of where the script
# is invoked from, so that relative imports (model, utility, loss, etc.) work.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import wandb
from freeze_utils import freeze_backbone


if __name__ == '__main__':
    # ------------------------------------------------------------------
    # Step A: Inject the globals that mainUni.options() and
    # mainUni.get_data_loader() read from mainUni's module namespace.
    #
    # options() is defined in mainUni.py and resolves names such as
    # `task`, `test_only`, `testset`, `batch`, `patch` etc. from
    # mainUni's global dict at call time. Normally these are set inside
    # mainUni's `if __name__ == '__main__':` block, so they are NOT
    # present in mainUni's namespace at import time. We inject them
    # here before calling options() so it finds them correctly.
    #
    # get_data_loader() similarly reads `srdatapath` and `testset`
    # from mainUni's global namespace, so those must be set too.
    # ------------------------------------------------------------------
    
    import mainUni as _mainUni_module

    # Task configuration — SR task (task=1), kidney_spleen dataset
    _mainUni_module.task       = 1
    _mainUni_module.test_only  = False
    _mainUni_module.testset    = 'kidney_spleen'
    _mainUni_module.batch      = 16
    _mainUni_module.patch      = 256

    # Pre-trained model path (identical to mainUni.py default)
    _mainUni_module.pre_train  = './experiment/Uni-SwinIR/model_best.pt'

    # Validation frequency
    _mainUni_module.test_every = 99999  # effectively disables intermediate testing; only final test at end of training

    # Data path — taken verbatim from mainUni.py; do not hardcode a different path
    _mainUni_module.srdatapath = 'c:/Users/LKC Lab/Desktop/korompis/dataset/unifmir/u_dataset_final_50x/'

    # savename default (options() uses this; will be overridden via args.save below)
    _mainUni_module.savename   = 'Uni-SwinIR%s/' % _mainUni_module.testset

    # ------------------------------------------------------------------
    # Step B: Import everything from mainUni into this module's global
    # namespace. Brings in: options, get_data_loader, Trainer, model,
    # loss, utility, torch, dataloader, os, rp, and all other names
    # that mainUni defines at module level (outside its __main__ block).
    # ------------------------------------------------------------------
    from mainUni import *
    # ------------------------------------------------------------------
    # Step C: Build args and apply Experiment B hyperparameter overrides.
    # options() reads defaults from mainUni's namespace (set above),
    # then we override specific values for Experiment B.
    # ------------------------------------------------------------------
    args = options()

    args.lr     = 1e-4          # scaled from 1e-4 with linear rule: 1e-4 × (32/4) → 8e-4, conservative middle ground 3e-4
    args.epochs = 30           # early stopping: PSNR converges fast with frozen backbone (~27K params)
    args.decay  = '75'          # halve LR at epoch 25 (half of 50 total)
    args.save   = 'Uni-SwinIR%s_expB/' % testset   # isolated experiment directory
    args.resume = -1            # resume from latest checkpoint (model_latest.pt)

    # Inject args back into mainUni's namespace so that get_data_loader()
    # (defined in mainUni, reads args from mainUni's globals) can find it.
    _mainUni_module.args = args

    # Standard setup — identical to the mainUni.py __main__ block
    torch.manual_seed(args.seed)
    checkpoint = utility.checkpoint(args)
    assert checkpoint.ok

    unimodel = model.UniModel(args, tsk=task, srscale=args.scale[0])
    wandb.init(
        project='unifmir-finetune',
        name='expB-frozen-backbone-%s' % testset,
        config={**vars(args), 'experiment': 'B', 'frozen': 'backbone', 'trainable_params': '~27K'},
    )

    # ============================================================
    # OVERRIDE train() — defined here, AFTER "from mainUni import *",
    # so this definition shadows the train() that was imported above.
    #
    # This function is identical to mainUni.train() with ONE addition:
    # the call to freeze_backbone() immediately after _model is created
    # but BEFORE Trainer is instantiated.
    #
    # WHY THIS PLACEMENT MATTERS:
    #   - model.Model.__init__ calls self.load() internally, so pretrained
    #     weights are already in place when Model() returns. Freezing
    #     after this call preserves the loaded pretrained values.
    #   - Trainer.__init__ calls utility.make_optimizer(), which filters
    #     parameters via: filter(lambda x: x.requires_grad, target.parameters())
    #     Freezing before Trainer creation ensures the optimizer only
    #     sees the ~27K SR head/tail params, not the full ~28M backbone.
    #     No changes to optimizer code are needed — it automatically
    #     respects requires_grad.
    # ============================================================
    def train():
        # Step 1: Build the model wrapper (loads pretrained weights internally)
        _model = model.Model(args, checkpoint, unimodel, rp=rp)

        # Step 2: Freeze the backbone — the only difference from mainUni.train()
        freeze_backbone(_model.model)
        print("backbone freezed")

        # Verification (uncomment to check after first epoch):
        # print(next(_model.model.layers[0].parameters()).grad)  # should be None
        # print(_model.model.conv_firstsr.weight.grad)           # should be non-None

        # Step 3: Remaining setup — identical to mainUni.train()
        _loss = loss.Loss(args, checkpoint)
        loader_train, loader_test = get_data_loader(t=task)

        t = Trainer(args, loader_train, loader_test, args.data_test, _model, _loss, checkpoint)
        while t.terminate():
            t.trainUni(tsk=task)

        checkpoint.done()
        wandb.finish()
    
    train()
