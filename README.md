# sORF_Trans2MS
sORF-Trans2MS is a two-module deep learning framework for predicting Ribo-seq-supported sORF translation and MS-supported microproteins using RNA and protein language model representations.

<div align="center">

# sORF-Trans2MS

**A two-module deep learning framework for sORF translation and MS-supported microprotein prediction**

Jiapeng He · Jingchen Sui · Qiufen Chen · Hailiang Hu · Chris Soon Heng Tan

Southern University of Science and Technology

[![Preprint](https://img.shields.io/badge/Preprint-bioRxiv-B31B1B)](https://doi.org/10.64898/2026.09.29.755517)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Overview](#overview) · [Benchmarks](#benchmarks) · [Getting started](#getting-started) · [Reproduction](#reproduction) · [Citation](#citation)

</div>

## Overview

sORF-Trans2MS addresses two complementary tasks in human microprotein discovery: prediction of Ribo-seq-supported sORFs and prediction of MS-supported microproteins without public Ribo-seq support. The modules are trained independently and produce separate scores.

| | Module I | Module II |
|---|---|---|
| Task | Ribo-supported translation | MS++Ribo− microprotein prediction |
| Input | Upstream, ORF and downstream RNA | RNA context and encoded protein |
| Representation | RNA-FM | RNA-FM + ESM-2 |
| Architecture | Position-aware Transformer | Multi-scale CNNs with feature fusion |
| Positive candidates before splitting | 9,579 | 14,697 |

<p align="center"><img src="assets/framework.png" width="720" alt="Dataset construction and two-module architecture"></p>

*Framework overview, Figure 1 of the preprint. Schematic diagrams created with BioRender.com.*

## Benchmarks

| Module | Evaluation dataset | AUROC | AUPR |
|---|---|---:|---:|
| I | Internal test | 0.870 | 0.874 |
| I | Independent GENCODE | **0.930** | **0.903** |
| II | Internal test | 0.804 | 0.797 |
| II | Independent MS | **0.785** | **0.773** |

Values are taken from the supplied Figure 2 and Figure 4 ROC/PR panels.

| Module I | Module II |
|---|---|
| ![Module I ROC and PR](assets/module1_benchmark.png) | ![Module II ROC and PR](assets/module2_benchmark.png) |

## Getting started

```bash
git clone https://github.com/stevencapeng/sORF_Trans2MS.git
cd sORF_Trans2MS
```

The research implementation uses Python, PyTorch, [RNA-FM](https://github.com/ml4bio/RNA-FM) and [ESM-2](https://github.com/facebookresearch/esm). The reported experiments used Linux and an NVIDIA RTX 3090 (24 GB). A pinned environment and standalone inference interface have not yet been verified.

### Input and output

The benchmark uses human sORFs encoding 30–150 amino acids, with up to 450 nt of transcript context on each side. RNA encoding retains the terminal stop codon; protein encoding excludes it. Module I and Module II return separate prediction scores, not sequential probabilities or experimentally confirmed translation/stability measurements.

See [installation and feature extraction](docs/usage.md) for commands and [release status](docs/release_status.md) for remaining requirements.

## Repository layout

```text
sORF_Trans2MS/
├── dataset/       # Dataset resources
├── model/         # Model resources
├── src/
│   ├── module1/   # Translation prediction experiments
│   ├── module2/   # MS-supported prediction experiments
│   └── preprocess/# Data preparation notebooks
├── assets/        # Manuscript figures for documentation
├── LICENSE
└── README.md
```

## Reproduction

The original research notebooks and training scripts are retained. Their server-specific paths must be adapted before execution.

- [Module I training notebook](src/module1/0_src_module1_train.ipynb)
- [Module I Transformer implementation](src/module1/stage1_rnafm_trans_position_v1_roc/)
- [Module II training notebook](src/module2/0_src_module2_train.ipynb)
- [Module II CNN implementation](src/module2/stage2_rnaesm_cnn_tuning_v1/)
- [Preprocessing notebooks](src/preprocess/)
- [Dataset resources](dataset/) and [model resources](model/)

The original workflows require token embeddings and matched datasets. See the linked notebooks for the research commands; they are not yet a portable quick-start pipeline.

## Biological insights and application

Ablation analyses highlight the upstream RNA context in Module I and both upstream RNA and N-terminal protein features in Module II. These are predictive associations rather than established regulatory mechanisms.

<p align="center"><img src="assets/case_study.png" width="760" alt="Prediction scores for literature-supported microproteins"></p>

*Literature-supported candidates, Figure 6 of the preprint.*

See [interpretation figures](docs/interpretation.md) for Figures 3 and 5.

## Citation

If you use this work, please cite the preprint:

```bibtex
@article{he2026sorftrans2ms,
  title = {sORF-Trans2MS: a two-module deep learning framework for sORF translation and MS-supported microprotein prediction},
  author = {He, Jiapeng and Sui, Jingchen and Chen, Qiufen and Hu, Hailiang and Tan, Chris Soon Heng},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.09.29.755517}
}
```

## Contact and license

For questions, please open a [GitHub issue](https://github.com/stevencapeng/sORF_Trans2MS/issues). Corresponding authors: Hailiang Hu (huhl@sustech.edu.cn) and Chris Soon Heng Tan (christan@sustech.edu.cn).

Code is distributed under the repository's [MIT license](LICENSE). Third-party models, datasets and manuscript figures may have separate terms.
