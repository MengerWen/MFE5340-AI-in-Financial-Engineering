# Graph-Enhanced Conditional Latent Factor Pricing

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Empirical asset pricing research completed at **CUHK-Shenzhen** (`MFE5340: AI in Financial Engineering`, supervised by Prof. Chuan Shi).

- **Main Project Directory**: [`Final Project/`](Final%20Project/)
- **Integrated Showcase Notebook**: [`Final Project/Final_Project_Integrated_Showcase.ipynb`](Final%20Project/Final_Project_Integrated_Showcase.ipynb)
- **Final Summary & Reports**: [`Final Project/reports/stage8_final_summary.md`](Final%20Project/reports/stage8_final_summary.md) · [`Final Project/reports/final_report_draft_en.md`](Final%20Project/reports/final_report_draft_en.md)

## Overview & Key Empirical Findings

Built a look-ahead-bias-controlled China A-share monthly equity panel (**90,351 stock-months**, **218 features**, **1,678 CSI 500 stocks** across **211 months**) to evaluate whether monthly dynamic stock graphs—combining return correlations, feature similarity, kNN sparsification, and static industry extensions—improve conditional beta and latent factor estimation over non-graph benchmarks (`MLP`, `IPCA-style`, `Conditional Autoencoder`).

- **Cross-sectional ranking**: Dynamic similarity-hybrid GCN outperformed the characteristic-only Conditional Autoencoder (`0.0374` vs. `−0.0008` rank IC) and edged `IPCA-style` (`0.0354`).
- **Graph ablations**: Beat static industry-only (`0.0144` rank IC) and frozen test-graph (`0.0017` rank IC) variants, showing that dynamic monthly graph structure captures signal beyond static industry groupings.
- **Economic value & honest trade-offs**: Led all four main-spec models in long-only value-weighted Sharpe (`1.18` at `10` bps transaction cost, `20.98%` annualized return), while `IPCA-style` remained stronger on raw out-of-sample $R^2$ (`−0.0071` vs. `−0.0111`) and long-short Sharpe.

See [`Final Project/README.md`](Final%20Project/README.md) for the full reproducible pipeline, configs, and stage-by-stage commands.
