
# Understanding When Handcrafted Acoustic Descriptors Generalise: A Geometry-Driven Analysis Across Languages and Synthesis Systems

Research code accompanying the study by Chakir, Gahi and El-Khatib (2026).

## Overview

This project investigates the acoustic conditions under which handcrafted speech descriptors generalise across languages and synthesis systems in audio deepfake detection.

Rather than focusing exclusively on classification performance, the study adopts a geometry-driven explanatory framework to investigate discriminability, invariance, generalisation and feature attribution.

## Acoustic Descriptors

The study considers nine acoustic descriptor families spanning three complementary signal dimensions:

| Dimension | Descriptor families |
|---|---|
| Spectral | MFCC, LFCC, CQCC |
| Phase | GD, PR, PD |
| Phonation | CPP, Jitter, Shimmer |

Together, these families form a 155-dimensional acoustic representation.

## Analytical Framework

The study is organised around four complementary research questions:

- SQ1 — Acoustic-space geometry.
- SQ2 — Discriminative invariance.
- SQ3 — Cross-language and cross-system generalisation.
- SQ4 — Feature attribution and interpretability.

A corpus-provenance control complements the analysis.

## Datasets

- [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD)
- [M-AILABS](https://www.caito.de/2019/01/03/the-m-ailabs-speech-dataset/)
- [GGMDDC](https://www.kaggle.com/datasets/artharking/ggmddc-original)

## Repository Structure

```text
.
├── pipeline_mlaad.py
├── pipeline_ggmddc.py
├── provenance_control.py
├── experiment_config.json
├── requirements.txt
└── src/
    ├── __init__.py
    ├── common.py
    ├── features.py
    ├── classifiers.py
    ├── stats_geometry.py
    └── sq_pipeline.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Citation

Chakir, K., Gahi, Y., & El-Khatib, K. (2026).
Understanding When Handcrafted Acoustic Descriptors Generalise:
A Geometry-Driven Analysis Across Languages and Synthesis Systems.
