<div align="center">
<h1>PRISM: Unified Multi-Layer Subspace Modeling for Cross-Domain OOD Detection</h1>

<!-- Badges -->
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://gkrumpl.github.io/prism/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-orange)](https://arxiv.org/abs/2609.06785)
[![Video](https://img.shields.io/badge/Video-YouTube-red)](https://youtu.be/VIEJMwV5Uqs)

</div>

## Overview

***PRISM*** is a **post-hoc out-of-distribution (OOD) detection** method that needs no retraining,
no OOD data, and no changes to the classifier.
It reads the intermediate stages of a frozen network, splits their combined representation into a principal subspace and its complement, and scores a sample by how unusual it looks in *both*.

<p align="center">
  <img src="docs/static/images/overview.png" alt="PRISM method overview" width="850"/>
</p>

---

## Paper abstract

Out-of-Distribution (OOD) detection remains a fundamental challenge for neural networks, whose predictions can be overconfident on inputs that deviate from the training distribution. 
Most post-hoc OOD detection methods derive scores from a single representation level (eg., logits or penultimate features) or combine multiple layers via depth selection or OOD-calibrated weighting.
However, because OOD shifts are diverse, the most informative representation level can vary strongly across OOD types and domains, making fixed-layer choices and OOD-calibrated aggregation brittle.
In this paper, we propose PRISM (Projected Representation with Intermediate-layer Subspace Modeling), a model-agnostic post-hoc OOD detection method that models a unified multi-layer feature representation rather than aggregating independently scored layers. 
PRISM fuses intermediate and deep features into a single hierarchical embedding, estimates an in-distribution (ID) principal subspace, and then combines two complementary signals: (i) a class-conditional Mahalanobis distance in the projected subspace and (ii) the residual energy orthogonal to the learned manifold.
This simple design avoids OOD-tuned layer weighting while capturing both in-subspace semantic deviations and off-subspace anomalies. 
Across diverse benchmarks spanning natural images, medical imaging, and industrial visual inspection, PRISM achieves consistent state-of-the-art cross-domain OOD detection performance with a single default configuration across all evaluated domains and architectures. 
We further show that PRISM incurs minimal inference overhead, making it practical for real-world deployment.

---

## Installation

Python 3.10+ and a CUDA-capable GPU (recommended).

```bash
git clone https://github.com/gkrumpl/prism
cd prism
pip install -r requirements.txt
```

---

## Dataset setup

Nothing to do — CIFAR-10, CIFAR-100 and their OOD suites are downloaded automatically by OpenOOD's
`Evaluator` into `data/` on first run. Checkpoints (OpenOOD v1.5, seeds 0/1/2) are downloaded into
`results/` by `run_prism.py`.

---

## Running

```bash
python run_prism.py                          # CIFAR-10 and CIFAR-100, seeds 0,1,2
python run_prism.py --id-data cifar10        # CIFAR-10 only
python run_prism.py --batch-size 200         # default batch size
```

Per-experiment metrics are pickled to `run_results/{dataset}_prism_seed{seed}.pickle`, and a
mean ± std table over the three seeds is printed at the end.

---

## Usage example

```python
from src.prism_postprocessor import PRISMPostprocessor

postprocessor = PRISMPostprocessor(layers=('layer1', 'layer2', 'layer3', 'layer4'))
postprocessor.setup(net, id_loader_dict, ood_loader_dict)   # id_loader_dict['train'] is used
pred, conf = postprocessor.postprocess(net, batch)
```

Any backbone works as long as the hooked modules emit `(B, C, H, W)` tensors — pass their names via
`layers`. Backbones with a different layout (channels-last, or `(B, T, D)` token sequences) need the
pooling reduction in `FeatureExtractor._make_hook` adjusted accordingly.

---

## 📚 References

```bibtex
@inproceedings{krumpl2026prism,
  title     = {Unified Multi-Layer Subspace Modeling for Cross-Domain OOD Detection},
  author    = {Krumpl, Gerhard and Avenhaus, Henning and Possegger, Horst},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

