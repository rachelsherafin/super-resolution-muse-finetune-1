"""
Prepare my_training_data.npz from paired .tif images for UniFMIR SR finetuning.
LR files: *_crop4x.tif   (input, low-quality 4x objective)
HR files: *_crop50x.tif  (target, high-quality 50x objective)
Both images are the same spatial resolution (scale=1 task).
"""

import os
import numpy as np
from tifffile import imread

TRAIN_DIR = r'c:/Users/LKC Lab/Desktop/korompis/dataset/unifmir/u_dataset_final_50x/train'
OUT_DIR   = r'c:/Users/LKC Lab/Desktop/korompis/dataset/unifmir/u_dataset_final_50x/train/kidney_spleen'
OUT_FILE  = os.path.join(OUT_DIR, 'my_training_data.npz')

os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(os.listdir(TRAIN_DIR))
lr_files = sorted([f for f in files if 'crop4x'  in f and f.endswith('.tif')])
hr_files = sorted([f for f in files if 'crop50x' in f and f.endswith('.tif')])

assert len(lr_files) == len(hr_files), "Mismatch between LR and HR file counts"
print(f"Found {len(lr_files)} image pairs")

X_list, Y_list = [], []
for lr_name, hr_name in zip(lr_files, hr_files):
    lr = imread(os.path.join(TRAIN_DIR, lr_name)).astype(np.float32)
    hr = imread(os.path.join(TRAIN_DIR, hr_name)).astype(np.float32)
    assert lr.shape == hr.shape, f"Shape mismatch: {lr_name} {lr.shape} vs {hr_name} {hr.shape}"
    # Add channel dim -> (H, W, 1)
    X_list.append(lr[..., np.newaxis])
    Y_list.append(hr[..., np.newaxis])
    print(f"  Loaded {lr_name} -> {hr_name}, shape {lr.shape}")

# Stack to (N, H, W, C)
X = np.stack(X_list, axis=0)
Y = np.stack(Y_list, axis=0)
print(f"\nX shape: {X.shape}, Y shape: {Y.shape}")

# axes='SYXC' after move_channel_for_backend (CSBDeep convention)
np.savez(OUT_FILE, X=X, Y=Y, axes='SYXC')
print(f"\nSaved to {OUT_FILE}")
