# Learning Contagion Dynamics on Complex Networks Using Graph Neural Networks

**B.Tech Project | Mathematics and Computing**

## Overview

Contagion processes such as epidemics, information spreading, and infections evolve through interactions between connected individuals in a network. Understanding and predicting these processes requires modelling how the state of one node influences its neighbours and how these local interactions collectively shape large-scale network dynamics.

This project explores the use of **Graph Neural Networks (GNNs) to learn and predict contagion dynamics on complex networks**. The central idea is to train a neural network to identify local transition rules from simulated network dynamics and use the learned model to predict how contagion evolves over time, including on previously unseen networks.

The project combines network science, stochastic dynamical systems, and deep learning to investigate how well learned models can capture the behaviour of different contagion processes.

The implementation and experimental framework are based on the methodology introduced in:

> C. Murphy, E. Laurence & A. Allard, *Deep learning of contagion dynamics on complex networks*, Nature Communications **12**, 4720 (2021).  
> https://doi.org/10.1038/s41467-021-24732-2

## Key Objectives

- Generate synthetic complex networks, including Erdős–Rényi (ER) and Barabási–Albert (BA) networks.
- Simulate different contagion processes and generate node-level time-series data.
- Develop a Graph Neural Network capable of learning local contagion transition probabilities.
- Train and evaluate models across different network structures and dynamical processes.
- Investigate how well trained models generalize to unseen networks.
- Study large-scale dynamical behaviour through bifurcation analysis.
- Explore the application of learned contagion models to real-world COVID-19 data from Spain.
- Compare neural approaches with conventional mechanistic and statistical models.

## Methodology

### 1. Network Generation and Contagion Simulation

Synthetic networks are generated using established network models:

- **Erdős–Rényi (ER):** Random networks where edges are formed independently with a specified probability.
- **Barabási–Albert (BA):** Scale-free networks generated through preferential attachment, resulting in highly connected hub nodes.

Contagion processes are simulated on these networks to generate time-series observations of node states and their neighbourhood configurations.

The experiments consider four types of dynamics:

- SIS (Susceptible–Infected–Susceptible)
- Complex contagion
- Interacting contagion
- Metapopulation contagion

### 2. Graph Neural Network Architecture

A GNN-based model is implemented using PyTorch to learn the relationship between a node's current state, its neighbouring nodes, and its probability of transitioning into another state.

The architecture uses an attention-based neighbourhood aggregation mechanism to capture local interactions.

The trained model predicts transition probabilities for different local configurations, allowing it to approximate the underlying contagion dynamics without explicitly specifying the complete transition rules during prediction.

### 3. Training and Evaluation

The models are trained using generated dynamical data and evaluated using:

- Pearson correlation between predicted and actual transition probabilities.
- Prediction errors across different node degrees.
- Comparison with maximum-likelihood estimation (MLE) baselines.
- Generalization across network structures.
- One-step-ahead prediction accuracy.

Ablation experiments are also conducted to investigate the contribution of different model components.

### 4. Generalization and Bifurcation Analysis

The trained GNNs are used as dynamical simulators on previously unseen Poisson networks.

Bifurcation analysis is performed by varying network connectivity and observing changes in the resulting contagion behaviour.

This helps investigate whether a model that learns local transition rules can also reproduce large-scale dynamical properties.

### 5. Real-World Application: Spain COVID-19

The framework is further explored using COVID-19 data from Spain, incorporating:

- Regional population information.
- COVID-19 case time series.
- Mobility matrices between provinces.
- Spatial interactions between geographical regions.

The learned models are evaluated against conventional approaches, including independent models (IND), fully connected models (FC), KP-GNN, vector autoregression (VAR), and a metapopulation model.

## Repository Structure

```text
BTP_contagion_gnn/
│
├── notebooks/
│   ├── 01_data_and_dynamics.ipynb
│   ├── 02_model_and_training.ipynb
│   ├── 03_synthetic_results.ipynb
│   ├── 04_bifurcation.ipynb
│   ├── 05_covid.ipynb
│   │
│   └── outputs/
│       ├── data/
│       ├── models/
│       ├── results/
│       ├── covid/
│       ├── figures/
│       └── logs/
│
├── data/
│   └── covid_raw/
│
├── report/
│   └── BTP_report.pdf
│
├── slides/
│   └── BTP_presentation.pptx
│
├── docs/
│   └── DECISIONS.md
│
└── requirements.txt
```

## Experimental Notebooks

| Notebook | Description |
|---|---|
| `01_data_and_dynamics.ipynb` | Network generation, contagion simulations, dataset creation and importance weighting. |
| `02_model_and_training.ipynb` | GNN architecture, training pipeline, prediction and ablation experiments. |
| `03_synthetic_results.ipynb` | Evaluation metrics, MLE baseline, degree-dependent errors and synthetic results. |
| `04_bifurcation.ipynb` | Simulation of learned dynamics on unseen networks and bifurcation analysis. |
| `05_covid.ipynb` | Spain COVID-19 dataset, model evaluation and comparison with alternative approaches. |

Each notebook contains explanations of the concepts, implementation details, experimental settings and corresponding results. Notebooks are designed to be independently understandable, with shared components reproduced where required.

## Setup and Installation

**Requirements:** Python 3.12 and CPU-compatible PyTorch.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab notebooks/
```

## Running the Experiments

The notebooks can be executed sequentially in the following order:

| Notebook | Main Experiment | Full Execution | Quick Mode |
|---|---|---:|---:|
| 01 | Data generation and simulations | ~5 min | ~1 min |
| 02 | GNN training and ablations | ~1.5–2 hrs | ~15 min |
| 03 | Synthetic evaluation and figures | Seconds | Seconds |
| 04 | Bifurcation experiments | ~1 hr | ~5 min |
| 05 | COVID-19 experiments | ~20 min | ~5 min |

Execution times are approximate and depend on hardware.

The notebooks support `QUICK_MODE = True` for faster experimentation. Computationally expensive operations are cached, including generated datasets, trained models and simulation results.

To recompute cached results, use `FORCE_RETRAIN = True` or `FORCE_REGENERATE = True` in the respective settings cells.

Training uses fixed random seeds and single-threaded execution for reproducibility.

## Results

### 1. Learning Contagion Transition Rules

The following table shows the Pearson correlation between the transition probabilities predicted by the GNN and the corresponding probabilities obtained from the underlying contagion dynamics.

| Training Network | SIS | Complex | Interacting | Metapopulation |
|---|---:|---:|---:|---:|
| ER | 0.99998 | 0.99983 | 0.99976 | 0.99986 |
| BA | 0.99959 | 0.99925 | 0.99934 | 0.99976 |

The results indicate that the model can accurately learn local transition probabilities across multiple contagion processes and network structures.

### 2. Real-World COVID-19 Prediction

One-step-ahead prediction performance on the Spain COVID-19 dataset:

| Model | In-sample Pearson r | Out-of-sample Pearson r |
|---|---:|---:|
| GNN | 0.983 | 0.939 |
| IND | 0.978 | 0.937 |
| FC | 0.971 | 0.816 |
| KP-GNN | 0.431 | 0.442 |
| VAR | 1.000 | 0.733 |

The GNN achieves strong out-of-sample performance, demonstrating the potential of learned network-based models for real-world contagion prediction.

### 3. Additional Results

The project also investigates:

- Generalization of learned dynamics across different network structures.
- Prediction errors as a function of node degree.
- Large-scale contagion behaviour through bifurcation diagrams.
- Performance differences between neural and conventional modelling approaches.

Detailed plots, experimental results and analysis are available in the notebooks and project report.

## Project Resources and Acknowledgements

This project builds upon the research and methodology presented in:

**Deep learning of contagion dynamics on complex networks**

C. Murphy, E. Laurence & A. Allard (2021), Nature Communications, 12, 4720.

- Research paper: https://doi.org/10.1038/s41467-021-24732-2

The original implementation was consulted to understand experimental details and resolve methodological ambiguities. The project includes its own PyTorch implementation, experimental notebooks, data-generation pipeline, evaluations and analysis.

The Spain COVID-19 data originate from the Centro Nacional de Epidemiología, Instituto Nacional de Estadística and Ministerio de Transportes, as documented in the original data repository.

## Project Documentation

For a more detailed explanation of the mathematical background, model architecture, implementation, experimental results, and observations, refer to:

- `report/BTP_report.pdf` – Detailed project report.
- `slides/BTP_presentation.pptx` – Project presentation.

---

**Technologies:** Python · PyTorch · NumPy · SciPy · NetworkX · Pandas · Matplotlib · Jupyter Notebook · Graph Neural Networks · Complex Networks · Dynamical Systems