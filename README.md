# Do Tabular Foundation Models Need Sparse Autoencoders?

Code, configurations, tests, and compact verified result tables for the paper:

> **Do Tabular Foundation Models Need Sparse Autoencoders? Spectral Dispersion, Feature Splitting, and Causal Steering in TabPFN-v2 and TabICLv2**

- **Preprint (alphaXiv):** [`2612.tabular-foundation-models-sparse-autoencoders`](https://www.alphaxiv.org/abs/2612.tabular-foundation-models-sparse-autoencoders) · **DOI:** [`10.83249/rsh3-0806`](https://doi.org/10.83249/rsh3-0806)
- **Paper PDF:** [`paper/main.pdf`](paper/main.pdf) ([direct alphaXiv PDF](https://www.alphaxiv.org/abs/2612.tabular-foundation-models-sparse-autoencoders.pdf))
- **Code / artifact repository:** [`https://github.com/lx9182/tfm-sae`](https://github.com/lx9182/tfm-sae)

## What this repository contains

A diagnostic pipeline (`tfm-sae`, v2 rigorous) auditing two pretrained Tabular Foundation Models — **TabPFN-v2** and **TabICLv2** — on 2,000 synthetic Structural Causal Model tables (14 ground-truth attributes) and 12 OpenML-CC18 datasets (5 stratified splits).

Main findings summarized in the paper:

1. **Matched-sparsity probing (RQ1).** A sparsity-matched PCA baseline (`TopK-PCA`, exact $L_0 = k$ per sample) beats `BatchTopK` SAEs on 9/10 layers at $k_p=1$ and 10/10 at $k_p=32$; SAE wins are confined to early localized missingness/corruption detectors.
2. **Spectral dispersion, self-repair, and causal patching (RQ2).** Participation Ratio relative to budget ($\mathrm{PR}/k$) predicts SAE causal patching gains much better than $\mathrm{eRank}/k$ (Spearman $\rho=+0.63$ vs. $+0.31$); fixed-mean ablations reveal a cell- versus row-level self-repair dissociation; energy-matched single-unit ablation confirms SAE latents carry causal signal while PCA concentrates impact in `PC0`.
3. **Cross-architecture universality (RQ3).** Readout subspaces remain aligned after residualizing out labels and logits ($\mathrm{CKA}_{\mathrm{res}}=0.691$), but individual SAE latents show no atomic alignment beyond untrained `Random SAE` nulls.
4. **Steering and transfer (RQ4).** Stream-matched rank-1 steering works in mid-layer TabICLv2 query streams, whereas ReLU SAE clamping fails under sign-flipped shortcuts due to one-sided sign blindness; logit inversion appears even at $\alpha=1.0$; zero-shot synthetic SAEs match leak-free 4-fold out-of-fold `Train-Fit PCA-32` at readout layers on OpenML-CC18 and lag at early high-dispersion layers.

## Repository layout

```text
├── configs/v2_rigorous.yaml        # Canonical configuration (seeds, layers, budgets, splits)
├── src/
│   ├── data/                       # Synthetic SCM generator + OpenML-CC18 loader/splitters
│   ├── hooks/                      # TabPFN-v2 and TabICLv2 activation extraction/intervention adapters
│   ├── sae/                        # BatchTopK / TopK / ReLU-L1 SAEs, AuxK, standardizer, baselines
│   └── eval/                       # Probing, causal patching/ablation, universality, steering metrics
├── scripts/
│   ├── extract_activations.py      # Extract/caches synthetic query activations (GPU)
│   ├── run_v2_pipeline.py          # Canonical v2 pipeline: rq1, rq2, rq3, rq4a, rq4b
│   ├── verify_v2_outputs.py        # Schema, provenance, zero-leakage & consistency verifier
│   ├── make_paper_figures.py       # Regenerates all 6 vector PDF figures from verified outputs
│   └── verify_paper_pdf.py         # Paper/figure readability & LaTeX hygiene QA
├── tests/test_v2_protocol_rigor.py # 10-test protocol rigor & zero-leakage suite
├── paper/                          # LaTeX source, bibliography, compiled PDF, vector figures
└── outputs/v2_rigorous/            # Compact verified result tables (CSV/JSON only)
```

### About `outputs/v2_rigorous/`

This repository versions the **compact verified result tables** (17 CSV/JSON files, ~2.3 MB) corresponding to all paper claims. Full run artifacts (checkpoints, partial caches, activation caches, logs; ~1.9 GB) are excluded by `.gitignore` and can be regenerated with the instructions below.

## Quick verification (fast, CPU-only)

```bash
python scripts/verify_v2_outputs.py --out_dir outputs/v2_rigorous --require_rq4b
python tests/test_v2_protocol_rigor.py
```

Expected: `[PASS] All verified v2 output artifacts ...` and `ALL 10/10 PROTOCOL RIGOR & ZERO-LEAKAGE TESTS PASSED!`.
The 10 tests cover AuxK dead-latent gradients and BatchTopK theta locking, scope validation, strict OpenML caps, bit-for-bit OOF PCA/standardizer invariance under test corruption, per-position self-repair hook invariance, disjoint 3-split steering and 4-way bridge, stream-matched calibration, residualized CKA/Hungarian null, exact vectorized AUROC, and strict OpenML loading.

## Environment setup

Reference package versions used for the paper: `tabpfn==10.3.0`, `tabicl==2.2.1` (Python >=3.11 required by `pyproject.toml`). Install a PyTorch build appropriate for your machine (CUDA-enabled if available), then:

```bash
python -m venv .venv
# Example for CUDA 12.4 (choose the build matching your driver):
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -e .
# Optional only for `scripts/verify_paper_pdf.py`:
.venv/bin/pip install pymupdf
```

Model checkpoints/caches are kept inside `.cache/` (excluded from git). OpenML datasets are fetched and cached inside `.cache/openml` on first use.

## Regenerating figures and verifying the paper PDF

```bash
# All inputs needed by make_paper_figures.py are in outputs/v2_rigorous/
python scripts/make_paper_figures.py

# Figure/PDF QA (fonts >= 7.5 pt, zero rasterization, bibliography/tex gates):
python scripts/verify_paper_pdf.py --preview_dir .preview --figs_only
python scripts/verify_paper_pdf.py --preview_dir .preview
```

`--preview_dir` is where 150-dpi page previews (if requested) are written; `.preview/` is gitignored.

## Reproducing the full benchmark from scratch (GPU recommended)

```bash
# 1) Extract and cache query activations for the 2,000 synthetic SCM tables (GPU recommended; resumable per model/layer)
python scripts/extract_activations.py \
  --config configs/v2_rigorous.yaml \
  --out_dir outputs/audit_fixes_v1/act_cache_2000

# 2) Run the canonical v2 pipeline into a fresh directory (all five stages)
python scripts/run_v2_pipeline.py \
  --config configs/v2_rigorous.yaml \
  --out_dir outputs/v2_reproduced \
  --stages all

# 3) Verify the reproduced outputs
python scripts/verify_v2_outputs.py --out_dir outputs/v2_reproduced --require_rq4b

# 4) Regenerate figures from reproduced outputs
python scripts/make_paper_figures.py --v2_dir outputs/v2_reproduced --out_dir paper/figures
```

Notes:
- The pipeline is resumable stage-by-stage/seed-by-seed; use a fresh `--out_dir` when starting a clean run. Do **not** point a reproduction run at the archived `outputs/v2_rigorous/` directory (it contains summary JSONs that the resume logic recognizes, without checkpoints).
- OpenML-CC18 runs are deterministic given the five split seeds (42–46) and strict $N_{\text{train}}\le512$, $N_{\text{test}}\le128$ caps.
- Full artifacts/checkpoints are intentionally not versioned; only compact CSV/JSON summary tables are archived here.

## Paper / citation / license

The manuscript source and compiled PDF live under [`paper/`](paper/), and the public preprint is hosted on [alphaXiv](https://www.alphaxiv.org/abs/2612.tabular-foundation-models-sparse-autoencoders) (DOI: [`10.83249/rsh3-0806`](https://doi.org/10.83249/rsh3-0806); machine-readable metadata in [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{2612.tabular-foundation-models-sparse-autoencoders,
  title     = {Do Tabular Foundation Models Need Sparse Autoencoders? Spectral Dispersion, Feature Splitting, and Causal Steering in TabPFN-v2 and TabICLv2},
  author    = {Binh Nguyen},
  year      = {2026},
  publisher = {alphaXiv},
  doi       = {10.83249/rsh3-0806},
  url       = {https://www.alphaxiv.org/abs/2612.tabular-foundation-models-sparse-autoencoders}
}
```

- **Code, scripts, configurations, tests, and compact result tables:** MIT License — see [`LICENSE`](LICENSE).
- **Paper text, PDF, and figures (`paper/`):** Creative Commons Attribution 4.0 International (CC BY 4.0) — see [`paper/LICENSE`](paper/LICENSE).
