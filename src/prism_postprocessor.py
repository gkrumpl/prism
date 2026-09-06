"""
PRISM: Projected Representation with Intermediate-layer Subspace Modeling.
"""

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from openood.postprocessors import BasePostprocessor

from .feature_extractor import RESNET_LAYERS, FeatureExtractor


@torch.no_grad()
def stack_layers(
    feats: Dict[str, torch.Tensor], layers: Sequence[str], normalize_per_layer: bool = True
) -> torch.Tensor:
    """L2-normalise each layer's pooled feature, then concatenate.

    Args:
        feats: ``{layer_name: (B, C)}`` pooled features.
        layers: the order in which to concatenate.
    Returns:
        ``(B, sum(C))`` on the same device as the inputs.
    """
    out = []
    for name in layers:
        v = feats[name].float()
        if normalize_per_layer:
            v = F.normalize(v, p=2, dim=1)
        out.append(v)
    return torch.cat(out, dim=1)


@torch.no_grad()
def fit_pca(
    X: torch.Tensor,
    y: torch.Tensor,
    k: int,
    max_samples: int = 10000,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
):
    """Fit a rank-``k`` PCA basis on a class-balanced subsample.

    Args:
        X: ``(N, D)`` ID-train features on CPU.
        y: ``(N,)`` integer labels on CPU.
        k: number of principal components (clipped to ``D``).
        max_samples: total size of the balanced subsample.
    Returns:
        ``(mu, W)`` with ``mu`` of shape ``(D,)`` and ``W`` of shape ``(D, k)``,
        both on ``device``.
    """
    N, D = X.shape
    k = min(k, D)
    y = y.long()

    mu = X.float().mean(dim=0)

    classes = torch.unique(y).tolist()
    per_class = max_samples // len(classes)
    remainder = max_samples - per_class * len(classes)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    idx_parts = []
    for i, c in enumerate(classes):
        idx_c = torch.nonzero(y == c, as_tuple=False).squeeze(1)
        take = per_class + (1 if i < remainder else 0)
        if take <= 0:
            continue
        if idx_c.numel() >= take:
            pick = torch.randperm(idx_c.numel(), generator=generator)[:take]
        else:
            pick = torch.randint(0, idx_c.numel(), (take,), generator=generator)
        idx_parts.append(idx_c[pick])

    idx = torch.cat(idx_parts, dim=0)
    idx = idx[torch.randperm(idx.numel(), generator=generator)]

    Xs = X.index_select(0, idx).to(device=device, dtype=torch.float32)
    Xs = Xs - mu.to(device)

    torch.manual_seed(seed)
    _, _, V = torch.pca_lowrank(Xs, q=k, center=False)  # V: (D, k)

    return mu.to(device).contiguous(), V[:, :k].contiguous()


@torch.no_grad()
def pca_project_and_residual(X: torch.Tensor, mu: torch.Tensor, W: torch.Tensor):
    """Split features into subspace coordinates and residual energy.

    Args:
        X: ``(B, D)``; mu: ``(D,)``; W: ``(D, k)`` -- all on the same device.
    Returns:
        ``Z`` of shape ``(B, k)`` (coordinates in the principal subspace) and
        ``r2`` of shape ``(B,)`` (squared norm of the part outside it).
    """
    Z = X @ W - mu @ W
    Xc = X - mu
    r2 = (Xc * Xc).sum(dim=1) - (Z * Z).sum(dim=1)
    return Z, r2.clamp(min=0)


@torch.no_grad()
def fit_mahalanobis(Z: torch.Tensor, y: torch.Tensor, num_classes: int, ridge: float = 1e-3):
    """Fit per-class means and one shared (pooled) covariance inside the subspace.

    Args:
        Z: ``(N, k)`` projected ID-train features on CPU.
        y: ``(N,)`` labels in ``0..num_classes-1``.
        ridge: added to the covariance diagonal before inversion.
    Returns:
        ``(mean, inv_cov)`` of shapes ``(num_classes, k)`` and ``(k, k)``.
    """
    Z = Z.float()
    y = y.long()
    k = Z.shape[1]

    mean = torch.empty((num_classes, k), dtype=torch.float32)
    centered = []
    for c in range(num_classes):
        Zc = Z[y == c]
        if Zc.shape[0] == 0:
            raise ValueError(f"class {c} has 0 samples in the ID train split")
        mean[c] = Zc.mean(dim=0)
        centered.append(Zc - mean[c])

    centered = torch.cat(centered, dim=0)
    cov = (centered.t() @ centered) / max(centered.shape[0] - 1, 1)
    cov = cov + ridge * torch.eye(k, dtype=torch.float32)
    return mean, torch.linalg.inv(cov)


@torch.no_grad()
def mahalanobis_min(
    Z: torch.Tensor, mean: torch.Tensor, inv_cov: torch.Tensor, mean_inv_mean: torch.Tensor
) -> torch.Tensor:
    """Squared Mahalanobis distance to the *nearest* class mean.

    Expanded as ``zSz - 2 zSm + mSm`` so all classes are scored with two matmuls.

    Args:
        mean_inv_mean: precomputed ``(mean @ inv_cov * mean).sum(1)``, shape ``(C,)``.
    Returns:
        ``(B,)`` distances.
    """
    ZS = Z @ inv_cov
    zSz = (ZS * Z).sum(dim=1, keepdim=True)  # (B, 1)
    zSm = ZS @ mean.t()  # (B, C)
    d2 = zSz - 2.0 * zSm + mean_inv_mean[None, :]
    return d2.min(dim=1).values


class PRISMPostprocessor(BasePostprocessor):
    """
    Args:
        config: unused, accepted for OpenOOD compatibility.
        pca_dim: number of principal components ``k``.
        pca_max_samples: size of the class-balanced subsample used for the PCA fit.
        seed: seed for the subsample and for ``pca_lowrank``.
        ridge: diagonal loading of the shared covariance.
        normalize_per_layer: L2-normalise each stage before concatenating.
        layers: module names to hook (four ResNet stages by default).
        fit_batch_size: chunk size for the projection passes during setup.
    """

    def __init__(
        self,
        config=None,
        pca_dim: int = 512,
        pca_max_samples: int = 10000,
        seed: int = 42,
        ridge: float = 1e-3,
        normalize_per_layer: bool = True,
        layers: Sequence[str] = RESNET_LAYERS,
        fit_batch_size: int = 1024,
    ):
        super(PRISMPostprocessor, self).__init__(config)
        self.pca_dim = pca_dim
        self.pca_max_samples = pca_max_samples
        self.seed = seed
        self.ridge = ridge
        self.normalize_per_layer = normalize_per_layer
        self.layers: List[str] = list(layers)
        self.fit_batch_size = fit_batch_size

        self.setup_flag = False
        self.APS_mode = False
        self.hyperparam_search_done = True

        self.fe = None
        self.mu = None  # (D,)     subspace origin
        self.W = None  # (D, k)   principal basis
        self.meanZ = None  # (C, k)   class means in the subspace
        self.invZ = None  # (k, k)   shared inverse covariance
        self.muSmu = None  # (C,)     precomputed term of the distance expansion

    @torch.no_grad()
    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict, id_loader_split: str = "train"):
        if self.setup_flag:
            return

        device = next(net.parameters()).device
        net.eval()
        self.fe = FeatureExtractor(net, self.layers)

        feats_all, labels_all = [], []
        for batch in tqdm(id_loader_dict[id_loader_split], desc="[PRISM] Collect ID features"):
            data = batch["data"].to(device, non_blocking=True).float()
            _, feats = self.fe(data)
            X = stack_layers(feats, self.layers, self.normalize_per_layer)
            feats_all.append(X.cpu())
            labels_all.append(batch["label"].to(torch.long))

        X_train = torch.cat(feats_all, dim=0).contiguous()
        y_train = torch.cat(labels_all, dim=0).contiguous()
        del feats_all, labels_all
        num_classes = int(y_train.max().item()) + 1
        print(
            f"[PRISM] {X_train.shape[0]} ID train samples, "
            f"{X_train.shape[1]}-d features from {len(self.layers)} layers, "
            f"{num_classes} classes"
        )

        self.mu, self.W = fit_pca(
            X_train, y_train, self.pca_dim, max_samples=self.pca_max_samples, seed=self.seed, device=device
        )

        Z_parts = []
        for start in tqdm(range(0, X_train.shape[0], self.fit_batch_size), desc="[PRISM] Project ID to subspace"):
            xb = X_train[start : start + self.fit_batch_size].to(device).float()
            Zb, _ = pca_project_and_residual(xb, self.mu, self.W)
            Z_parts.append(Zb.cpu())
        Z_train = torch.cat(Z_parts, dim=0)
        del X_train, Z_parts

        meanZ, invZ = fit_mahalanobis(Z_train, y_train, num_classes, self.ridge)
        self.meanZ = meanZ.to(device)
        self.invZ = invZ.to(device)
        self.muSmu = ((self.meanZ @ self.invZ) * self.meanZ).sum(dim=1)
        print("[PRISM] Setup done.")

        self.setup_flag = True

    @torch.no_grad()
    def postprocess(self, net: nn.Module, data: Any):
        if not self.setup_flag:
            raise RuntimeError("[PRISM] setup() must be called before postprocess().")

        logits, feats = self.fe(data)
        X = stack_layers(feats, self.layers, self.normalize_per_layer)

        Z, r2 = pca_project_and_residual(X, self.mu, self.W)
        sP = mahalanobis_min(Z, self.meanZ, self.invZ, self.muSmu)

        score = sP * r2  # larger = more OOD
        conf = (-score).cpu().float()  # larger = more ID
        pred = logits.argmax(dim=1).cpu()
        return pred, conf
