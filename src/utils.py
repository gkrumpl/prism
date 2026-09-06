"""Utility functions for downloading checkpoints and building the experiment list."""

import os
import zipfile

import torch

from openood.networks.resnet18_32x32 import ResNet18_32x32

# Google Drive IDs for the OpenOOD v1.5 checkpoints
CKPT_GDRIVE_IDS = {
    "cifar10_res18_v1.5": "1byGeYxM_PlLjT72wZsMQvP6popJeWBgt",
    "cifar100_res18_v1.5": "1s-1oNrRtmA0pGefxXJOUVRYpaoAML0C-",
}

# Checkpoint directory names after unzipping
CKPT_DIRS = {
    "cifar10": "cifar10_resnet18_32x32_base_e100_lr0.1_default",
    "cifar100": "cifar100_resnet18_32x32_base_e100_lr0.1_default",
}

NUM_CLASSES = {"cifar10": 10, "cifar100": 100}

SEEDS = [0, 1, 2]


def download_checkpoint(ckpt_key, store_path):
    """Download and extract a checkpoint from Google Drive if not present."""
    import gdown

    os.makedirs(store_path, exist_ok=True)

    id_data = ckpt_key.split("_")[0]
    if os.path.isdir(os.path.join(store_path, CKPT_DIRS[id_data])):
        print(f"Checkpoint {ckpt_key} already present, skipping download.")
        return

    print(f"Downloading checkpoint: {ckpt_key}...")
    dl_path = store_path if store_path.endswith("/") else store_path + "/"
    gdown.download(id=CKPT_GDRIVE_IDS[ckpt_key], output=dl_path)

    zip_path = os.path.join(store_path, ckpt_key + ".zip")
    if os.path.exists(zip_path):
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(store_path)
        os.remove(zip_path)
    print(f"Checkpoint {ckpt_key} ready.")


def setup_checkpoints(id_data_list, ckpt_root):
    """Download all required checkpoints."""
    for id_data in id_data_list:
        download_checkpoint(f"{id_data}_res18_v1.5", ckpt_root)


def get_experiments(id_data_list, ckpt_root):
    """Build the experiment list: one entry per (dataset, seed)."""
    experiments = []
    for id_data in id_data_list:
        for seed in SEEDS:
            experiments.append(
                {
                    "id_name": id_data,
                    "model_class": ResNet18_32x32,
                    "num_classes": NUM_CLASSES[id_data],
                    "ckpt": os.path.join(ckpt_root, CKPT_DIRS[id_data], f"s{seed}", "best.ckpt"),
                    "seed": seed,
                }
            )
    return experiments


def load_backbone(exp, device):
    """Instantiate the backbone and load its checkpoint."""
    backbone = exp["model_class"](num_classes=exp["num_classes"])
    backbone.load_state_dict(torch.load(exp["ckpt"], map_location="cpu"))
    backbone.to(device)
    backbone.eval()
    return backbone
