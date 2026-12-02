<div class="pagebreak"></div>

## 3. The paper's method, and why each piece is there

### 3.1 Problem statement

The dynamics $\mathcal M$ acts on a known network $G = (V, E, \Phi, \Omega)$ with optional node
attributes $\Phi_i$ (e.g. population) and edge attributes $\Omega_{ij}$ (e.g. mobility flow). We
observe a time series $D = (X, Y)$ of consecutive snapshots. The key modelling assumption (paper
Eq. 3) is locality and time invariance:

$$y_i = f\bigl(x_i, \Phi_i, x_{\mathcal N_i}, \Phi_{\mathcal N_i}, \Omega_{i\mathcal N_i}\bigr),$$

the same $f$ for every node and every time. For a stochastic dynamics $y_i$ is the *transition
probability vector* (one entry per possible next state); what we observe is the realised next state
$\tilde y_i$. The model $\hat{\mathcal M}$ is a GNN $\hat f$ with parameters $\Theta$ trained so that
$\hat f \approx f$. Because $\hat f$ is local, it can be applied to any other network $G'$ (Eq. 4).

### 3.2 Architecture (paper Fig. 6, Table 1)

1. **Shared input MLP** $\xi_i = \hat f_{\text{in}}(x_i[, \Phi_i])$: lifts the raw state (a single
   integer for the discrete dynamics, the three fractions for the metapopulation) to $d = 32$
   features. For the COVID model the input is a sequence of the last $L$ states and $\hat f_{\text{in}}$
   is a stack of Elman RNNs whose last output is kept.
2. **Edge MLP** $\psi_{ij} = \hat f_{\text{edge}}(\Omega_{ij})$ (only when edges have weights).
3. **Attention aggregation** (Eqs. 11–12):
   $$a_{ij} = \sigma\bigl(A(\xi_i) + B(\xi_j) + C(\psi_{ij})\bigr), \qquad
   \nu_i = \xi_i + \sum_{j\in\mathcal N_i} a_{ij}\,\xi_j,$$
   with $A, B, C$ affine maps to a scalar and $\sigma$ the logistic function. Two deliberate choices:
   the coefficient is in $(0,1)$ *per edge* (no softmax across neighbours) and the aggregation is a
   *sum*, so $\nu_i$ can represent “how many infected neighbours” and not just “what fraction”. Several
   such modules run in parallel (2, 2, 4, 8 heads for the four dynamics) and their outputs are
   concatenated.
4. **Output MLP** $\hat y_i = \hat f_{\text{out}}(\nu_i)$ followed by a softmax (probability vector)
   for the stochastic dynamics and the metapopulation fractions, identity for the COVID incidence.

### 3.3 Loss and training protocol

* **Loss** (Eqs. 6, 13): importance-weighted cross-entropy on the *observed* outcomes
  $\tilde y_i(t)$ for the stochastic dynamics (noisy but realistic targets), and on the true fractions
  for the deterministic metapopulation dynamics. For COVID the loss is the weighted MSE.
* **Weights** $w_i(t) \propto \rho^{-\lambda}$ with $\lambda = 0.5$ (contagion) and $\lambda = 1$
  (metapopulation); $\rho$ by exact counting of $(x_i, \ell_i)$ for discrete states (Eq. 16) and by
  kernel density estimates of degree, node/edge attributes and mean state for continuous states (Eq. 17).
* **Optimiser**: rectified Adam (RAdam, $\beta = (0.9, 0.999)$), initial learning rate $10^{-3}$
  halved every 10 epochs, weight decay $10^{-4}$, 30 epochs.
* **Validation**: at every time step 10 nodes (synthetic) or 20 % of the nodes (COVID) are drawn with
  probability $\propto w_i(t)$ and excluded from the training loss; the model with the lowest
  validation loss is kept.

### 3.4 Data generation (paper, “Synthetic data generation”)

Sample a network; draw a random initial state (fractions of nodes in each state drawn uniformly on
the simplex, then nodes assigned i.i.d.); record $(X_t, \tilde Y_t)$; every $t_s$ steps re-draw the
initial state. The *resampling time* $t_s = 2$ for the contagion dynamics keeps the dataset
diverse (it would otherwise sit in the endemic state), while $t_s = 100$ for the metapopulation
dynamics follows whole epidemics. Contagion models: one network of $|V| = 1000$ nodes,
$T = 10^4$ snapshots, $\langle k\rangle = 4$. Metapopulation: weighted directed networks obtained by
removing a random fraction $p = 1 - \ln(1 - \mu + e\mu)$, $\mu \sim U(0,1)$, of the edges of an ER/BA
network and drawing weights $\Omega_{ij} \sim U(0,1)$; populations $N_i \sim \text{Poisson}(10^4)$ with
$\sim 10^{-5}$ initially infected.

### 3.5 Experiments and their purpose

| Experiment | Question answered |
|---|---|
| Fig. 1: transition probabilities vs $\ell$ (GT / GNN / MLE) | Did the GNN learn the *rule* $\alpha(\ell)$, $\beta$, and is it smoother than per-configuration MLE? |
| Fig. 2: prediction vs target, $r$; error vs degree, ER vs BA | How accurate is it overall and per local structure; does a heterogeneous training network help? |
| Fig. 3: bifurcation diagrams on unseen Poisson networks | Does the learned rule *transfer* to new structures and reproduce phase transitions and hysteresis? |
| Figs. 4–5: Spain COVID-19 with IND / FC / KP-GNN / VAR / metapopulation baselines | Does it work on real, noisy, aggregated data and how does it compare with alternatives? |

<div class="pagebreak"></div>

## 4. Our implementation

The whole project is five self-contained Jupyter notebooks (`notebooks/`), run in order. Each one
starts with a settings cell holding every hyper-parameter, explains each step in a short markdown
cell, and imports nothing from the project: the pieces two notebooks share (the dynamics, the model
class, the plotting style) are repeated where they are needed so that each notebook can be read on its
own. All training is single-threaded (`torch.set_num_threads(1)`) with fixed seeds and is bit-for-bit
reproducible. No `torch_geometric`: the aggregation is a scatter-add (`index_add_`).

### 4.1 Mapping paper → notebooks

| Paper section / equation | Notebook, cell | Notes |
|---|---|---|
| Network ensembles (ER, BA, Poisson), sparsified weighted networks | **01**, "Networks": `erdos_renyi`, `barabasi_albert`, `poisson_network`, `weighted_directed` | edge list `(2, E)`: node `edge_index[1, e]` receives a message from `edge_index[0, e]`; undirected graphs store both directions |
| SIS, Eqs. 18–21 | **01**, class `SIS` | $\alpha(\ell) = 1-(1-\gamma)^\ell$, constant $\beta$; `outcome_from_counts(x, l)` is the local rule $f$ |
| Complex contagion, Eq. 22 | **01**, class `PlanckSIS` | normalisation $z(\eta)$ from the Lambert-W position of the maximum |
| Interacting contagion, Eqs. 23–24 | **01**, class `SISSIS` | 4 states, “source” boost as in the authors' `AsymmetricSISSIS` |
| Metapopulation, Eqs. 25–27 | **01**, class `MetaSIR` | without the self-term (deviation D-07) |
| Data-generation algorithm | **01**, `generate_discrete`, `generate_continuous`, `build_dataset` | resampling every $t_s$ steps, re-seed if the process dies |
| Importance weights, Eqs. 15–16 | **01**, `discrete_importance_weights` | exact counts of $(x_i, \ell_i)$ |
| Importance weights, Eq. 17 | **01**, `continuous_importance_weights` | Gaussian KDEs of $(\log N_i, \log\Omega_i)$ per degree class and of $\bar x(t)$ |
| Validation by importance weight | **01**, `validation_mask` | 10 nodes (100 for the metapopulation) per snapshot, drawn $\propto w$ |
| Local configurations and the MLE baseline | **01**, `configuration_table`; **03**, `load_run` | distinct $(x_i, \ell_i)$, true probabilities, observed transition counts |
| Input MLP / RNN, Eq. 8 | **02**, `ContagionGNN.encode` | `encoder="mlp"` or `"rnn"` (COVID) |
| Attention, Eqs. 11–12 | **02**, class `AttentionAggregation` | logistic per-edge coefficient, unnormalised sum, heads concatenated; `aggregation="mean"` / `"none"` for the ablation and the IND baseline |
| Output MLP, Eq. 10 | **02**, `ContagionGNN.f_out` | softmax or identity |
| Loss, Eqs. 6, 13 | **02**, `weighted_cross_entropy` | weights normalised per snapshot |
| RAdam, lr schedule, weight decay, best-validation selection | **02**, `run_epoch`, `train_model` | one snapshot = one optimisation step; models cached in `outputs/models/` |
| Prediction over the whole dataset | **02**, `evaluate_discrete`, `evaluate_continuous` | mean GNN prediction per configuration; node-time pairs for the metapopulation |
| Pearson $r$, error vs degree, Fig. 1 curves, Fig. 2 | **03** | reads only the stored tables |
| Bifurcation diagrams, Fig. 3 | **04**, `GNNSimulator`, `sweep_stochastic`, `sweep_metapopulation` | adaptive continuation in $\langle k\rangle$ for both branches |
| COVID dataset | **05**, section 1 | rebuilt from the raw files (D-10) |
| COVID GNN, IND, FC, KP-GNN, VAR, metapopulation, Figs. 4–5 | **05**, sections 3–7 | Table 1 “COVID-19” column; baselines as in the Methods |

### 4.2 How the code is organised

```
BTP_contagion_gnn/
  notebooks/01_data_and_dynamics.ipynb    networks, 4 dynamics, data generation, weights, configuration tables
  notebooks/02_model_and_training.ipynb   GNN, loss, training loop, prediction; ablations (mean aggregation, lambda)
  notebooks/03_synthetic_results.ipynb    MLE, Pearson r, error vs degree -> Figures 1, 2, ablation table
  notebooks/04_bifurcation.ipynb          GNN as a simulator on Poisson networks -> Figure 3
  notebooks/05_covid.ipynb                COVID data, GNN + baselines -> Figures 4, 5
  notebooks/outputs/                      data/ models/ results/ covid/ figures/  (every expensive step is cached)
  data/covid_raw/                         raw case, population, mobility and map files
  report/  slides/  docs/DECISIONS.md  README.md
```

Each notebook caches what it computes (datasets, trained models, sweeps), so re-running it after the
first time only regenerates tables and figures; the `FORCE_RETRAIN` / `FORCE_REGENERATE` switches
force a recomputation, and `QUICK_MODE` shortens every run for a demonstration. Run times with the
full settings on one CPU core: 01 ≈ 5 min, 02 ≈ 1.5 h (2 h with the ablations), 03 seconds,
04 ≈ 1 h, 05 ≈ 20 min.

### 4.3 The core of the model in code

```python
# notebook 02, class AttentionAggregation (abridged)
def forward(self, xi, edge_index, edge_feat=None):
    src, dst = edge_index[0], edge_index[1]                 # message j (src) -> i (dst)
    x_self = relu(self.w_self(xi)).view(N, H, d)            # per-head map of the centre node
    x_nbr  = relu(self.w_nbr(xi)).view(N, H, d)             # per-head map of the neighbours
    logit = (x_self * self.attn_self).sum(-1)[dst] \
          + (x_nbr  * self.attn_nbr ).sum(-1)[src] + self.attn_bias        # A(ξ_i) + B(ξ_j)
    if self.attn_edge is not None:
        logit = logit + (edge_feat.unsqueeze(1) * self.attn_edge).sum(-1)   # + C(ψ_ij)
    a = torch.sigmoid(logit)                                                 # a_ij ∈ (0,1), one per edge
    agg = torch.zeros(N, H, d).index_add_(0, dst, x_nbr[src] * a.unsqueeze(-1))   # Σ_j a_ij ξ_j
    return (x_self + agg).reshape(N, H * d)                                  # ν_i, heads concatenated
```

The whole snapshot (all 1000 nodes) is one batch; one optimisation step per snapshot, 10,000
steps per epoch.

### 4.4 What we did differently and why (summary; full list in Section 7)

* **Plain PyTorch re-implementation in five notebooks** rather than running the authors' `dynalearn`
  package: the released code lacks the `scripts/sources/` directory that the launchers import, depends
  on a 2021 `torch_geometric`, and is organised around a SLURM cluster. A compact re-implementation
  was more defensible and easier to run.
* **Multi-head concatenation and per-head ReLU maps** as in the released code (Table 1 lists the
  shapes as if heads were averaged). Our parameter counts (8,676 / 8,676 / 17,256 / 30,183) therefore
  differ from Table 1 (6,698 / 6,698 / 11,188 / 99,883) while the architecture is otherwise identical.
* **Complex-contagion parameters** $(\eta, \beta) = (6, 0.08)$ from the released code rather than
  $(8, 0.06)$ from the Methods text; the paper's own Fig. 1b (peak at $\ell \approx 17 = 2.82\times 6$,
  recovery line at 0.08) and Fig. 3b (transition at $\langle k\rangle \approx 4$) were produced with the
  code values. We ran both.
* **Metapopulation self-term**: the released code omits the within-region term $\alpha(i_j, N_j)$ of
  Eq. 26, and Fig. 3d can only be reproduced without it; we follow the code (`MetaSIR.effective_rate`, notebook 01).
* **Metapopulation training set**: 50 networks × 1000 nodes × 100 steps (the released launcher's
  values) instead of the 10 × 100 × 100 stated in the text; see Section 7.3.
* **COVID dataset rebuilt from the raw files** because the released processed file is misaligned
  (Section 5.2).
* **Bifurcation sweeps** with 30 values of $\langle k\rangle$ (authors: 50–60) and $G(N,p)$ Poisson
  networks (authors: configuration model), to keep the eight sweeps under an hour of CPU in total.
* **Single-threaded training** everywhere, so that every number in this report can be reproduced
  bit-for-bit by re-running the notebooks (Section 8 reports how much multi-threaded runs of the same
  code differ).
