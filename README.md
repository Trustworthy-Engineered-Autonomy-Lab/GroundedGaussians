# GroundedGaussians (gsplat Fork)

**Undergraduate Realization Thesis — December 2026**

This repository is my fork of [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) developed for **GroundedGaussians** as part of my undergraduate realization thesis (December 2026): [Grounding Gaussian Splats in Racetrack Shape (PDF)](./Grounding_Gaussian_Splats_in_Racetrack_Shape.pdf).

## Major Modifications vs. Upstream `gsplat`

Compared to upstream `gsplat`, the major modifications live in `examples/` and add track-aware training losses, evaluation metrics, and dataset/tooling support:

- **Soft Dice Track Loss & Evaluation (`examples/simple_trainer.py`):** Differentiable soft HSV track masking (`soft_orange_mask_torch`) with a Soft Dice track loss (`track_dice_loss`, unused functionality) and `Track Dice` evaluation.
- **Differentiable C1 Cubic B-Spline Centerline Loss & Metric (`examples/simple_trainer.py`, `examples/spline_fit.py`):** C1 cubic B-spline centerline fitting and exact Bernstein Gram-matrix integrated L2 curve loss/metric (`spline_loss` and `eval_spline_err`), supporting row-scan and geodesic skeleton centerline extraction.
- **Cross-Track Error (CTE) Loss & Dataset Support (`examples/cte_loss.py`, `examples/datasets/colmap.py`):** Differentiable Cross-Track Error loss (`cte_loss.py`) alongside `vision_cte.csv` label loading and `SIMPLE_RADIAL_FISHEYE` camera distortion support in `colmap.py`.
- **Trainer Defaults, Guardrails & Tooling (`examples/simple_trainer.py`, `examples/pyproject.toml`, `examples/uv.lock`, `examples/constraints.txt`):** GroundedGaussians trainer defaults (`sh_degree=1`, `packed=True`), distributed `sparse_grad` guardrails, CLI override logging, and `uv`-managed CUDA 13.0 dependency configurations.
