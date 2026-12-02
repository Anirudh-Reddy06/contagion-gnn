<div class="titlepage">

<h1>Learning Contagion Dynamics on Complex Networks with Graph Neural Networks</h1>

<p class="sub">A replication study of Murphy, Laurence &amp; Allard, <em>“Deep learning of contagion dynamics on complex networks”</em>, Nature Communications 12:4720 (2021)</p>

<p class="meta">B.Tech Project — Learning Report<br>
November 2026</p>

<p class="meta small">This project re-implements the method of the paper in plain PyTorch as five self-contained
Jupyter notebooks, regenerates every dataset, trains every model and reproduces Figures 1–5. All numbers
and figures in this document come from runs of those notebooks (<code>notebooks/</code>); nothing is
copied from the paper except where explicitly labelled “paper”.</p>

</div>

<div class="pagebreak"></div>

## Contents

[TOC]

<div class="pagebreak"></div>

## 1. Introduction and motivation

### 1.1 The problem

When a disease (or a rumour, or a behaviour) spreads through a population, the spread is shaped by
*who interacts with whom* — a network — and by *how* the thing passes from one node to a neighbour —
the local mechanism. Classical epidemiology writes the mechanism down by hand: in the
susceptible–infected–susceptible (SIS) model, every infected neighbour independently infects you with
probability $\gamma$ per time step, and you recover with probability $\beta$. Such *mechanistic models*
are interpretable and cheap, but they are only as good as the assumptions we put into them. Real
contagions violate those assumptions in many ways: several pathogens may interact, social contagions
are not independent per contact, mobility between regions mixes populations in complicated ways.

The paper we replicate asks a different question: **can we *learn* the local mechanism directly
from time-series data, without assuming its functional form?** Their answer is a graph neural
network (GNN) that takes the state of a node and of its neighbours and outputs the probability of
the node's next state. Because the GNN only ever looks at a node's immediate neighbourhood, the
learned rule is *local* and *permutation invariant*, so once trained it can be run as a simulator
on *any* network, including ones it has never seen. The authors demonstrate this on four synthetic
dynamics of increasing complexity and on the real COVID-19 incidence of the 52 Spanish provinces.

### 1.2 What this project does

Our goal was to replicate the paper end to end as a B.Tech project, understanding every component
well enough to re-implement it, run it, and explain it. Concretely we:

1. implemented the four ground-truth dynamics from the paper's equations (18)–(27);
2. implemented the GNN architecture (shared input MLP, multi-head *unnormalised* attention
   aggregation, output MLP) and the training protocol (importance-sampling weights, weighted
   cross-entropy, RAdam, learning-rate schedule, validation by importance weight) in plain PyTorch,
   organised as five notebooks that run top to bottom;
3. trained all eight synthetic models (four dynamics × Erdős–Rényi / Barabási–Albert networks) at
   the paper's full size ($|V| = 1000$, $T = 10^4$, 30 epochs) and compared the learned transition
   probabilities with the ground truth and with maximum-likelihood estimates (Fig. 1 and 2 of the paper);
4. used the trained models as simulators on unseen Poisson networks to recover the bifurcation
   diagrams of the four dynamics (Fig. 3);
5. rebuilt the Spain COVID-19 dataset from the raw files, trained the COVID GNN and all five
   baselines (IND, FC, KP-GNN, VAR, mechanistic metapopulation) and compared one-step forecasts (Figs. 4–5);
6. ran two optional ablations (importance-sampling exponent $\lambda$, attention vs mean
   aggregation).

Section 7 lists every point where we deviated from the paper and why. The most interesting findings
of the replication are two small inconsistencies between the published text and the authors'
released code, which we had to resolve to reproduce their figures (Sections 7.1 and 7.2).

### 1.3 How to read this report

Section 2 explains the background from scratch (compartmental models, random networks, GNNs,
importance sampling …) so that the method can be followed without prior knowledge. Section 3
explains the paper's method and *why* each piece is there. Section 4 maps our implementation to the
notebooks. Section 5 describes the datasets. Section 6 presents our results next to the paper's.
Sections 7–9 cover deviations, limitations and future work; Section 10 is a glossary and Section 11
a set of likely viva questions with model answers.

<div class="pagebreak"></div>

## 2. Background theory

### 2.1 Compartmental models: SIS and SIR

A *compartmental* model divides a population into health classes (compartments) and specifies the
rates at which individuals move between them.

**SIS.** Two compartments, susceptible ($S$) and infected ($I$). An infected individual recovers to
$S$ and can be re-infected (think of the common cold). On a network, node $v_i$ with $\ell_i$
infected neighbours becomes infected in one time step with probability

$$\alpha(\ell) = 1 - (1-\gamma)^{\ell},$$

which is simply “the probability that at least one of $\ell$ independent transmission attempts,
each succeeding with probability $\gamma$, succeeds”. Recovery happens with a constant probability
$\beta$. For a long time the disease either dies out (absorbing state, nothing infected) or settles
into an *endemic* state where a stable fraction of nodes is infected (the *prevalence*).

**SIR.** Three compartments; recovered ($R$) individuals are immune. The epidemic eventually burns
out, and the quantity of interest is the *outbreak size*: the final fraction of recovered individuals.

Both models are *Markovian* (the future depends only on the present state) and *local* (a node's
transition depends only on itself and its neighbours). These two properties are exactly what the GNN
assumes.

### 2.2 Simple, complex and interacting contagion

* **Simple contagion** means independent transmission per contact, as in SIS above: the infection
  probability grows monotonically and saturates with the number of infected neighbours.
* **Complex contagion** drops independence. The paper uses the non-monotonic infection function
  $$\alpha(\ell) = \frac{1}{z(\eta)}\,\frac{\ell^3}{e^{\ell/\eta} - 1},$$
  shaped like Planck's black-body law (chosen for its shape, not for physics). It rises to
  $\alpha = 1$ at $\ell^\ast \approx 2.82\,\eta$ and then *decreases*: a behaviour that is “too
  popular” in your neighbourhood becomes less attractive. No independent-contact model can produce
  this, so it tests whether the GNN can learn arbitrary local rules.
* **Interacting contagion (SIS–SIS)** runs two SIS diseases at once. Node states are the four
  combinations $S_1S_2, I_1S_2, S_1I_2, I_1I_2$. A node already infected by one disease catches the
  other with the boosted probability $1-(1-\zeta\gamma_g)^{\ell_g}$; $\zeta > 1$ means synergy
  (the paper uses $\zeta = 50$). The 4×4 transition table (paper Eq. 24) couples the two diseases in
  a way that depends on the *joint* neighbourhood composition, which the GNN must learn from 4-state
  inputs.

### 2.3 Metapopulation models

In a *metapopulation* model, nodes are not individuals but *regions* (cities, provinces) that hold
$N_i$ people, and edges carry *mobility flows* $\Omega_{ij}$ (average number of people travelling
from region $j$ to region $i$). The state of a region is the fraction of its inhabitants in each
compartment, $x_j = (s_j, i_j, r_j)$. The paper's deterministic SIR metapopulation dynamics is

$$f(x_j) = \bigl(s_j - s_j\tilde\alpha_j,\; i_j - i_j/\tau_r + s_j\tilde\alpha_j,\; r_j + i_j/\tau_r\bigr),\qquad
\tilde\alpha_j = \frac{k_j\sum_{l\in\mathcal N_j}\Omega_{jl}\,\alpha(i_l, N_l)}{\sum_{n\in\mathcal N_j}\Omega_{jn}},$$

with the per-day infection rate $\alpha(i,N) = 1-(1-R_0/(\tau_r N))^{iN} \approx 1 - e^{-R_0 i/\tau_r}$,
$R_0$ the basic reproduction number and $\tau_r$ the mean recovery time. The imported infection
pressure is a flow-weighted average of the neighbours' infection rates, scaled by the degree. This
dynamics is *continuous-state* and *deterministic*, which changes how targets and importance
weights are handled (Section 3.4).

### 2.4 Networks: ER, BA and Poisson degree distributions

A network $G = (V, E)$ has $|V| = N$ nodes and $|E|$ edges; the *degree* $k_i$ of a node is its
number of neighbours and the *degree distribution* $P(k)$ is the fraction of nodes with degree $k$.
The *average degree* is $\langle k\rangle = 2|E|/N$.

* **Erdős–Rényi (ER)** $G(N, M)$: $M$ edges placed uniformly at random. Degrees are concentrated
  around $\langle k\rangle$ (binomial, approximately Poisson); with $\langle k\rangle = 4$ the
  maximum degree in our 1000-node networks was 11. ER networks are *homogeneous*.
* **Barabási–Albert (BA)**: grown by preferential attachment (each new node links to $m$ existing
  nodes with probability proportional to their degree). The degree distribution is heavy-tailed,
  $P(k) \sim k^{-3}$; with $m = 2$ we get $\langle k\rangle \approx 4$ but a maximum degree of 91.
  BA networks are *heterogeneous* and expose the GNN to a much wider range of neighbourhood sizes,
  which is why models trained on BA generalise better (Section 6.2).
* **Poisson networks** $G(N, p)$ with $p = \langle k\rangle/(N-1)$ have a Poisson degree
  distribution with mean $\langle k\rangle$. They are used *only* at test time, with $\langle k\rangle$
  swept from very sparse to dense, to see whether the GNN has learned a rule that transfers to
  structures it never saw.

### 2.5 Phase transitions, bifurcation diagrams and hysteresis

For a fixed dynamics, the long-term outcome depends on the network's connectivity. Below a
*critical* average degree the disease dies out (prevalence 0); above it a finite fraction stays
infected. A *bifurcation diagram* plots the stationary prevalence against $\langle k\rangle$:

* **Continuous transition** (SIS, metapopulation): the prevalence grows smoothly from zero past
  the critical point.
* **Discontinuous transition** (complex and interacting contagion): the prevalence jumps. Moreover
  there is a *bistable* window where both the absorbing and the endemic states are stable, so the
  outcome depends on where you start — *hysteresis*. Starting from nearly nobody infected one
  follows the lower branch; starting from everybody infected one follows the upper branch and the
  disease persists at lower $\langle k\rangle$ than it could invade.

Recovering these diagrams on *unseen* networks is the paper's strongest test: the GNN must have
learned the mechanism, not memorised the training network.

### 2.6 Graph neural networks and message passing

A GNN computes a representation of each node by repeatedly (i) transforming node features with
shared neural networks and (ii) *aggregating* the features of neighbours along the edges. One
layer of message passing reads

$$h_i' = \phi\Bigl(h_i,\; \bigoplus_{j\in\mathcal N_i} \psi(h_i, h_j, e_{ij})\Bigr),$$

where $\psi$ builds a *message* from each neighbour, $\bigoplus$ is a permutation-invariant
*aggregation* (sum, mean, max …) and $\phi$ updates the node. Because the same $\phi, \psi$ are
applied at every node, the model has a fixed number of parameters regardless of $N$, respects the
symmetry “relabelling nodes does not change the dynamics”, and can be applied to any graph.
This is exactly the structure of a local, permutation-invariant dynamical rule
$y_i = f(x_i, x_{\mathcal N_i})$, which is why GNNs are natural here.

### 2.7 Attention and GAT

In a Graph Attention Network (GAT, Veličković et al. 2018) the aggregation weights are learned:
$a_{ij} = \mathrm{softmax}_j(\text{score}(h_i, h_j))$, so that each neighbour's influence depends
on the pair of features. The softmax forces $\sum_j a_{ij} = 1$: the result is a *weighted average*
of the neighbours. Averaging is fine for tasks like node classification, but for dynamics it
destroys information: the SIS infection probability depends on *how many* infected neighbours there
are, and the average of neighbour states only knows the *fraction*. The paper therefore replaces
the softmax by a logistic function and the average by an *unnormalised sum* (Section 3.2). Our
ablation (Section 6.5) confirms that a mean-based aggregation fails badly on these tasks
($r = 0.80$ vs $0.9996$ for SIS).

### 2.8 Importance sampling and the loss re-weighting

The training set is generated by simulating the dynamics, so some local configurations (e.g. a
degree-4 node with one infected neighbour) occur millions of times while others (a degree-90 hub
with 60 infected neighbours) occur a handful of times. A plain average loss would let the model
ignore the rare configurations, yet those are exactly the ones needed to generalise to new
networks. *Importance sampling* corrects a sample from one distribution ($\rho$, the empirical
configuration distribution) into an estimate under another (uniform) by weighting each sample by
$1/\rho$. The paper relaxes this with an exponent $0 \le \lambda \le 1$:

$$w_i(t) \propto \rho\bigl(k_i, x_i(t), \ell_i(t)\bigr)^{-\lambda},$$

where $\lambda = 0$ is the plain average and $\lambda = 1$ is full importance sampling. $\rho$ is
estimated by counting configurations in the dataset (discrete states) or with kernel density
estimates (continuous states). The same weights are used to draw the *validation* nodes, so the
model is selected on the rare configurations too.

### 2.9 Cross-entropy, maximum likelihood and the Pearson coefficient

For a node in state $x$ whose true next-state distribution is $y$ and predicted distribution
$\hat y$, the cross-entropy $L(y,\hat y) = -\sum_m y_m \log \hat y_m$ is minimised when
$\hat y = y$. In practice we never observe $y$, only the realised next state $\tilde y$ (a one-hot
vector); minimising the cross-entropy against $\tilde y$ over many samples still recovers $y$ in
expectation, because $\mathbb E[\tilde y] = y$. This is the *maximum-likelihood* principle applied
to a parametric model.

The **MLE baseline** of the paper is maximum likelihood *without* a model: for every observed
configuration $(x, \ell)$, estimate the transition probability as the empirical fraction of times
that transition happened. It is unbiased but needs many samples per configuration and cannot say
anything about configurations never observed; the GNN shares parameters across all configurations
and therefore interpolates.

The **Pearson correlation coefficient** $r = \mathrm{cov}(Y,\hat Y)/(\sigma_Y\sigma_{\hat Y})$
between all targets and all predictions is the paper's global accuracy measure; the *error* is
$1 - r$, computed separately per degree class to see where the model struggles.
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
<div class="pagebreak"></div>

## 5. Datasets

### 5.1 Synthetic datasets (generated by our code)

| Dynamics | Networks | $N$ | $T$ | $t_s$ | $\lambda$ | Targets | Distinct configurations $(x_i,\ell_i)$ |
|---|---|---|---|---|---|---|---|
| SIS $(\gamma,\beta)=(0.04,0.08)$ | 1 ER / 1 BA | 1000 | 10,000 | 2 | 0.5 | observed next state | 156 (ER) / 1,489 (BA) |
| Complex $(\eta,\beta)=(6,0.08)$ | 1 ER / 1 BA | 1000 | 10,000 | 2 | 0.5 | observed next state | 156 / 1,489 |
| Interacting $(\gamma_1,\gamma_2,\beta_1,\beta_2,\zeta)=(0.01,0.012,0.19,0.22,50)$ | 1 ER / 1 BA | 1000 | 10,000 | 2 | 0.5 | observed next state | 5,452 / 120,343 |
| Metapopulation $(R_0,\tau_r)=(8.31,7.5)$ | 50 weighted directed ER / BA | 1000 | 100 per network | 100 | 1.0 | true fractions | continuous |

The ER training networks have $\langle k\rangle = 4.00$ and maximum degree 11; the BA networks have
$\langle k\rangle = 3.99$ and maximum degree 91 (1,996 edges). Each dataset holds $10^7$ node-time
samples. The importance weights span a factor $\sim 10^3$ on BA (from 3.1 for the most common
configuration to 3,160 for the rarest), only $\sim 40$ on ER, reflecting the much wider range of
local structures a BA network provides. Ten validation nodes per snapshot are drawn $\propto w_i(t)$.

### 5.2 The Spain COVID-19 dataset and how it was processed

**Sources** (all shipped in the authors' data repository, no download needed): daily confirmed cases
per province from the Centro Nacional de Epidemiología (`cases-timeseries-20210327.csv`, 450 days from
1 Jan 2020 to 25 Mar 2021, 53 ISO codes including the pseudo-province `NC` = province not recorded);
2019 populations from the Instituto Nacional de Estadística (`population-data.csv`); and the
origin–destination mobility matrices of the 2018 Ministerio de Transportes pilot study
(`province_mobility.data`, 52×52 matrices for *plane, car, bus, boat, train* and their sum, summed over
the four periods of the day and averaged over the 29 daily matrices of the study, in INE numeric
province order).

**Processing** (notebook 05, section 1). We pivot the cases to a (day × province) matrix, map the 52
ISO codes onto the 52 INE codes with an explicit table, read the populations (Spanish thousand
separators), and store the five mobility layers as directed weighted edge lists where an edge $j \to i$
carries the flow from $j$ to $i$. Totals: 3,224,993 cases (22,807 `NC` cases dropped), 47.0 million
inhabitants, a maximum of 6,977 cases in one province on one day (Madrid). The merged network has
2,639 directed edges (mean in-degree 50.8, essentially complete), the plane layer 1,544, car 2,242,
bus 953, boat 467, train 1,824.

**Why we did not use the released `spain-covid19-dataset.h5`.** Inspecting it against the raw files
showed three defects: (i) its 52 time-series columns are the first 52 ISO codes *in order of
appearance* in the raw CSV, which includes `NC` and drops Zamora; (ii) the columns are in ISO-code
order while the network nodes are in INE order, so node $i$ of the mobility network and column $i$ of
the time series are different provinces for 49 of the 52 nodes (Madrid happens to coincide);
(iii) `population.data` is a copy of the case time series (the processing notebook pickles the wrong
variable) and the h5 population attribute is a single scalar (7,190.46 = mean daily national
incidence). Since our GNN uses the population as a node attribute and the mobility edges as the
interaction structure, we rebuilt an aligned dataset from the raw files. The paper's conclusion that
the mobility network “might not have contributed significantly” should be read with this in mind.

**Protocol.** Inputs: the last $L = 5$ daily incidences of each province ($L = 7$ for KP-GNN) and its
population (log-standardised); target: the incidence of the next day. Incidence is standardised with
the in-sample mean and standard deviation ($\mu = 99.5$, $\sigma = 290.8$ cases) and predictions are
reported in cases. In-sample = first 350 days (training + validation, 20 % of nodes per day drawn
$\propto w$), out-of-sample = last 100 days (16 Dec 2020 – 25 Mar 2021, the third wave).

![Fig. 4 — The rebuilt Spain COVID-19 dataset.](../notebooks/outputs/figures/fig4_covid_data.png)

<p class="caption"><b>Figure 4 (our replication).</b> (a) Merged mobility network drawn on the
province centroids (edges above the 60th percentile of flow; node size ∝ population). (b) Daily
incidence of the 52 provinces, each rescaled by its maximum, ordered by population; the grey area is
the in-sample period.</p>

<div class="pagebreak"></div>

## 6. Results and comparison with the paper

All runs: CPU only, one thread (Apple M-series), seed 1 for data and training, seed 7 for the
bifurcation sweeps.  Training cost per model: SIS and complex 9 min, interacting 13 min,
metapopulation 9 min, COVID GNN 4 min.  The timing pilot (2 epochs, $T = 1000$) measured 1.8 ms per
optimisation step, so the full protocol was affordable and **no reduction of network size, series
length or epochs was needed** for the synthetic models.

### 6.1 Learned transition probabilities (paper Fig. 1)

![Fig. 1](../notebooks/outputs/figures/fig1_transition_probabilities.png)

<p class="caption"><b>Figure 1 (our replication).</b> Infection (blue) and recovery (red)
probabilities as functions of the number of infected neighbours $\ell$ for the GNN trained on the BA
network: ground truth (solid), GNN (dashed, shaded band = ±1 std over configurations sharing $\ell$),
MLE (symbols, ±1 binomial standard error). Left: SIS, right: complex contagion.</p>

The GNN recovers both the monotone SIS infection curve and the non-monotone Planck curve, including
the recovery probability (0.081 vs 0.08 for both dynamics, at $\ell = 0$). At $\ell = 1$ it predicts
0.0400 (SIS, exact) and 0.0159 (complex, GT 0.0180); the complex infection curve returns to 0.005 at
$\ell = 80$ (GT 0.003). As in the paper, the GNN curve is *smoother* than the MLE: beyond
$\ell \approx 60$ only a few hub nodes supply observations (8 samples at $\ell = 80$ for SIS) and the
MLE scatters with large error bars, whereas the GNN interpolates through them because all its
parameters are shared across configurations. Two honest imperfections: the SIS infection curve is
slightly below GT between $\ell \approx 30$ and 50 (0.830 vs 0.841 at $\ell = 45$), and the predicted
*recovery* probability drifts away from the constant 0.08 for very large $\ell$ where data are scarce
(0.069 and 0.071 at $\ell = 80$ for SIS and complex, from 57 and 61 samples).

### 6.2 Prediction accuracy and error vs degree (paper Fig. 2)

![Fig. 2](../notebooks/outputs/figures/fig2_accuracy.png)

<p class="caption"><b>Figure 2 (our replication).</b> Rows 1–2: GNN prediction vs target for every
distinct local configuration (stochastic dynamics) or a 30,000-point subsample of node-time pairs
(metapopulation), for GNNs trained on ER (green) and BA (blue) networks; $r$ is the Pearson coefficient.
Row 3: error $1-r$ per degree class for the GNN and, where defined, for the MLE.</p>

{{include:tables/paper_vs_ours_fig2.md}}

<p class="caption"><b>Table 1.</b> Pearson coefficient $r$ between predictions and targets over the
complete dataset: paper (read from the panels of their Fig. 2) vs ours (notebook 03). Δr is in
units of $10^{-4}$. Parameter counts differ because of the multi-head concatenation (deviation D-03).</p>

Every one of our eight models reaches $r \ge 0.9992$, within $3\times10^{-4}$ of the published value
in seven of eight cases and better than it in six. The qualitative messages of the paper are reproduced:

* **GNN vs MLE.** On BA networks the MLE degrades for high-degree nodes because each configuration
  is seen a handful of times: $r_{\text{MLE}} = 0.988$ (SIS), $0.994$ (complex) and only $0.720$
  (interacting, 120,343 distinct configurations for $10^7$ samples) against $r_{\text{GNN}} =
  0.9996, 0.9993, 0.9993$. On ER networks, where there are only 156–5,452 configurations, the MLE is
  as good as or slightly better than the GNN, exactly as in the paper's panels i–k.
* **Error vs degree.** The GNN error grows mildly with $k$ ($10^{-6} \to 10^{-3}$) while the MLE
  error jumps by two orders of magnitude beyond $k \approx 10$ (SIS, complex) and three orders for the
  interacting dynamics. The BA-trained model extends to $k = 91$ with an error below $10^{-2}$ in all
  cases, whereas the ER-trained model has simply never seen $k > 11$ (its curve stops there), which is
  the paper's argument for training on heterogeneous networks.
* **Metapopulation.** $r = 0.9998$ (BA) and $0.9999$ (ER); the scatter around the diagonal is visibly wider
  than for the discrete dynamics (as in the paper's panels d, h), the error rises with degree above
  $k \approx 20$ for the BA model (paper panel l shows the same shape).

The training curves (notebook 02, `outputs/figures/nb02_training_curves.png`) are flat after about
epoch 15 for all synthetic models (the validation loss at epoch 15 is within 0.01 of its final value
in every run); the selected (best-validation) epoch is between 22 and 30 for every run.

### 6.3 Bifurcation diagrams on unseen networks (paper Fig. 3)

![Fig. 3](../notebooks/outputs/figures/fig3_bifurcation.png)

<p class="caption"><b>Figure 3 (our replication, notebook 04).</b> Stationary prevalence (outbreak size
for the metapopulation) on Poisson networks with $N = 2000$ and varying $\langle k\rangle$, obtained by
simulating the ground truth (black circles) and the BA-trained GNN used as a simulator (blue
triangles); 5 networks (10 for the metapopulation) per point, error bars = std. Filled symbols: runs
started near the absorbing state and continued towards larger $\langle k\rangle$; open symbols: started
fully infected and continued towards smaller $\langle k\rangle$. Dashed lines: average degree(s) of the
training network(s). The same sweeps for the ER-trained models are in
`outputs/figures/fig3_bifurcation_er_trained.png`.</p>

{{include:tables/bifurcation_summary.md}}

<p class="caption"><b>Table 2.</b> Summary of the sweeps for both the BA- and ER-trained models.
“First $\langle k\rangle$ with prevalence > 0.1” locates the take-off of each branch (0.1 is above the GNNs' spurious floor); the “spurious floor” is the
mean GNN prevalence in the region where the true dynamics is extinct.</p>

* **Simple contagion.** The GNN reproduces the continuous transition and the whole endemic branch
  (mean absolute difference 0.006 where GT > 0.05). Its only defect is a small spurious prevalence
  of ≈ 0.04 below the threshold ($\langle k\rangle < 2.2$), i.e. it predicts a slightly non-zero
  infection probability for a node with *no* infected neighbours ($\hat\alpha(0) = 9\times10^{-4}$
  instead of 0). In a 2000-node network this tiny leak sustains a few percent prevalence. The paper's
  Fig. 3a shows the same feature at a smaller magnitude.
* **Complex contagion.** The GNN gets the *location* of the transition right but not its *shape*. The
  truth jumps abruptly from 0 to 0.46 between $\langle k\rangle = 4.25$ and 4.4 on the absorbing branch
  and keeps a prevalence of 0.2–0.36 down to $\langle k\rangle = 3.85$ on the epidemic branch — a
  bistable window ≈ 0.5 wide. The GNN instead rises *smoothly* from its floor (0.06 at 3.6) through
  0.13, 0.21, 0.31 at $\langle k\rangle$ = 3.85, 4.0, 4.1 to 0.39 at 4.4, and its two branches nearly
  coincide (0.13 vs 0.13 at 3.85, 0.31 vs 0.27 at 4.1): the discontinuous, bistable transition is
  rendered as a continuous one passing through the middle of the true hysteresis loop. Above the
  transition the GNN is ≈ 0.05 below GT (0.45 vs 0.50 at $\langle k\rangle = 4.5$, 0.67 vs 0.71 at 6).
  The ER-trained model behaves the same way (Table 2). The paper's panel b shows both branches matched;
  this is a partial discrepancy of our replication, discussed in Section 8.
* **Interacting contagion.** The upper (epidemic) branch is reproduced almost exactly (mean
  difference 0.031). The GT absorbing branch stays extinct until $\langle k\rangle \approx 5.8$, with
  one large error bar at 5.8 where some of the five networks took off and others did not, as in the
  paper's panel c. Here our BA-trained GNN is **not** faithful: it leaves the absorbing state at
  $\langle k\rangle \approx 4.3$ (where the truth is still extinct) and sits on a spurious floor of
  ≈ 0.05 below that, so for $4.3 < \langle k\rangle < 5.8$ it predicts an endemic state that does not
  exist. The ER-trained interacting model, whose configurations are far less diverse but much better
  sampled, does better: its absorbing branch stays at ≈ 0.01 up to $\langle k\rangle \approx 5$ and
  takes off at 5.25 (truth 5.9), and its epidemic branch collapses at 4.4–4.6 (truth 4.6–4.7). With
  120,343 distinct configurations the BA dataset spreads $10^7$ samples very thinly, and small errors in
  the rarely-seen “almost everyone susceptible” configurations are amplified when the GNN is iterated
  as a simulator. The paper reports an essentially perfect panel c, so this is a genuine discrepancy of
  our replication (Section 8).
* **Metapopulation.** The outbreak size curve is reproduced over the whole range (mean difference
  0.008; the GNN lags slightly at the onset: 0.09 vs 0.16 at $\langle k\rangle = 1.04$, 0.32 vs 0.35 at
  1.21, equal from 1.4 on). The transition is at $\langle k\rangle \approx 1$, the percolation threshold
  of a Poisson network, because with $R_0 = 8.31$ an outbreak reaches every region connected to the
  seeds: the curve is essentially the size of the giant component. The ER-trained model is a little
  less good at the onset (mean difference 0.038).

### 6.4 Spain COVID-19 (paper Figs. 4–5)

![Fig. 5](../notebooks/outputs/figures/fig5_covid_results.png)

<p class="caption"><b>Figure 5 (our replication, notebook 05).</b> (a, b) One-step-ahead predictions
vs targets in and out of sample for our GNN, KP-GNN, IND, FC and VAR, with Pearson coefficients.
(c) GNN forecasts for each province (rescaled by its maximum, best fit at the top; red = over-,
blue = under-estimation). (d) National daily incidence: observed, GNN, KP-GNN, VAR (left axis) and
the mechanistic metapopulation model (right axis).</p>

{{include:tables/covid_summary.md}}

<p class="caption"><b>Table 3.</b> COVID-19 one-step-ahead forecasting results. Persistence
($\hat x(t+1) = x(t)$) is a naive reference we added; it is not in the paper.</p>

{{include:tables/paper_vs_ours_fig5.md}}

<p class="caption"><b>Table 4.</b> Paper (legend of their Fig. 5a, b) vs ours.</p>

The ranking and the qualitative story of the paper are reproduced:

* **In sample** all neural models except KP-GNN fit well ($r = 0.97$–$0.98$; paper 0.985–0.988) and
  VAR fits almost perfectly ($r = 0.9999$; paper 0.9993) — with 13,572 free parameters for 345
  training days it interpolates the training period.
* **Out of sample** VAR and FC collapse ($r = 0.73$ and $0.82$; paper 0.48 and 0.63): the models
  that are free to learn arbitrary interactions between the 52 provinces over-fit. Our GNN ($0.939$;
  paper 0.946) and IND ($0.937$; paper 0.9445) generalise and are statistically indistinguishable,
  which is the paper's key observation: during a period of confinement the provincial dynamics were
  driven mostly by *within*-province processes, and the GNN is robust to the (largely spurious)
  mobility edges. KP-GNN fails in and out of sample ($0.43 / 0.44$; paper 0.58 / 0.48) because its
  normalised GCN aggregation averages away the node's own history — although its *national* forecast
  (sum over provinces) is good ($r = 0.96$), i.e. it learns the national trend but not which province
  the cases belong to.
* **Mechanistic metapopulation model** with $(R_0, \tau_r) = (2.5, 7.5)$ and no account of
  confinement over-estimates the incidence by about two orders of magnitude (median ratio 123, peak
  4.2 million vs 39,351 cases); the paper reports “over an order of magnitude”. Its *shape* correlates
  with the truth ($r = 0.83 / 0.90$) because it is driven by the observed incidence.
* **Honest caveat we add.** The naive persistence forecast reaches $r = 0.937$ out of sample and
  the lowest MSE of all models. One-step-ahead daily incidence is strongly autocorrelated, so a high
  $r$ is a low bar; the neural models are only slightly better than “tomorrow = today”. This is a
  property of the task, not a bug, and it is worth stating in a viva.

### 6.5 Optional extras (kept separate from the replication)

{{include:tables/extras.md}}

<p class="caption"><b>Table 5.</b> Ablations on the SIS/complex BA setting (notebook 02, section 6;
notebook 03, section 4). “Mean error for $k \ge 20$” averages $1-r$ over the degree classes of the
hubs.</p>

* **Importance-sampling exponent.** With $T = 10^4$ and a 1000-node network all three values of
  $\lambda$ give $r \ge 0.9996$; $\lambda = 1$ is marginally best on the hubs ($2.9\times10^{-4}$ vs
  $5.6\times10^{-4}$ at $\lambda = 0.5$ and $4.4\times10^{-4}$ at $\lambda = 0$). The validation losses
  are not comparable across $\lambda$ because the validation *weights* change with it. The effect is
  small here because the BA network already supplies a wide spread of configurations.
* **Aggregation.** Replacing the paper's unnormalised attention sum by a GCN-like normalised mean
  ($\nu_i = \xi_i + \frac1{k_i}\sum_j \xi_j$) collapses the accuracy to $r = 0.797$ (SIS) and $0.728$
  (complex). This is the paper's central architectural claim (their Sec. “Attention mechanism” and
  Supplementary III F) and our clearest confirmation of it: an average cannot count infected
  neighbours.
<div class="pagebreak"></div>

## 7. Deviations from the paper and their justification

Every item below is also logged in `docs/DECISIONS.md` with its identifier.

| ID | What we did differently | Why |
|---|---|---|
| D-01 | Re-implemented the method in plain PyTorch as five self-contained notebooks instead of running the authors' `dynalearn` package. | The released launchers import a `scripts/sources/` directory that is not in the archive; the package pins `torch_geometric ≥ 1.6.3` / `sklearn` from 2021 and targets a SLURM cluster. A compact re-implementation can be read, defended and run end to end. |
| D-02 | Aggregation written with `index_add_` (scatter-add), no `torch_geometric`. | Eq. 12 is an unnormalised sum over the edge list; a scatter-add implements it exactly and removes a heavy, version-sensitive dependency. |
| D-03 | Multi-head attention with per-head affine + ReLU maps and head **concatenation** before the output MLP. | This is the authors' released configuration (`concat=True`, `linear_source/linear_target` in `DynamicsGATConv`). Table 1's `Linear(32,32)` first output layer suggests mean-pooling the heads; concatenation is more expressive and is what the code does. Our parameter counts (8,676 / 8,676 / 17,256 / 30,183) therefore differ from Table 1 (6,698 / 6,698 / 11,188 / 99,883). |
| D-04 | Importance weights keyed on the full summary $(x_i, \ell_i)$ — the counts of neighbours in every state. | This is Eqs. 15–16 of the paper. The released default `weight_type="state"` keys on $(x_i, k_i)$ only; we follow the text. |
| D-05 | “Poisson networks” = $G(N, p)$ with $p = \langle k\rangle/(N-1)$. | For $N = 2000$ the degree distribution of $G(N,p)$ is Poisson($\langle k\rangle$) to excellent accuracy; the authors' configuration-model construction with a truncated Poisson sequence adds complexity without changing the result. |
| D-06 | Bifurcation sweeps: 30 values of $\langle k\rangle$, 5 (stochastic) / 10 (metapopulation) networks per value, $T = 1000$, $N = 2000$. | The authors used 50–60 values with 5 / 20 samples. Halving the grid keeps the eight sweeps under one CPU-hour in total while resolving the transitions. The authors' adaptive-initial-condition continuation is reproduced so both branches of the discontinuous transitions are followed. |
| D-07 | Metapopulation dynamics **without** the within-region term $\alpha(i_j, N_j)$ of Eq. 26. | The released `DeterministicEpidemics.infection` does not include it. With $R_0 = 8.31$ the self-term alone would make every isolated region infect itself completely, so the outbreak size could not vanish for sparse networks as in the paper's Fig. 3d. We follow the code; adding the term back is a one-line change in `MetaSIR.effective_rate` (notebook 01). |
| D-08 | Metapopulation training set: 50 networks × 1000 nodes × 100 steps (values of the released `run-synthetic-continuous.py`) instead of 10 × 100 × 100 (Methods text). | We trained both during the first phase of the project. In our first bifurcation sweep (a deterministic seed of $10^{-6}$ infected in *every* region) the 10 × 100 model produced no outbreak for $\langle k\rangle < 1$ while the ground truth did; with the authors' stochastic seeding (used in the final figures) both models follow the truth and the larger one is slightly closer at the transition (0.055 vs 0.036 against GT 0.161 at $\langle k\rangle = 1.04$; 0.603 vs 0.545 against 0.610 at 1.56). The 50 × 1000 run costs 9 min and is the more faithful reading of what produced Fig. 3d; it is the one the notebooks run. |
| D-09 | Complex-contagion parameters $(\eta, \beta) = (6, 0.08)$ (released `DynamicsConfig.plancksis`) instead of $(8, 0.06)$ (Methods text). | The paper's figures were produced with the code values: Fig. 1b peaks at $\ell \approx 17 = 2.82\times6$ (with $\eta = 8$ it would peak at 23) and its recovery line is at 0.08; the Fig. 3b transition near $\langle k\rangle = 4$ appears only with $(6, 0.08)$ — with $(8, 0.06)$ our ground-truth simulations place it at $\langle k\rangle \approx 5.2$–5.5. Both were trained in the first phase of the project (the $(8, 0.06)$ models reach $r = 0.9996$ / $0.9998$); the notebooks run $(6, 0.08)$. |
| D-10 | Spain COVID-19 dataset rebuilt from the raw files. | Three defects of the released processed file (misaligned province order, `NC` in place of Zamora, population array equal to the cases); see Section 5.2. |
| D-11 | Stochastic dynamics trained on the *observed* next states; metapopulation on the true fractions. | As stated in the paper's “Training settings”. |
| D-12 | Importance weights normalised per snapshot (one snapshot = one batch). | Eq. 6 normalises over the whole training set; the authors' `weighted_cross_entropy` normalises per batch. With batches of 1000 nodes the two are nearly identical. |
| D-13 | **No reduction** of $N$, $T$, epochs or heads for the synthetic models. | The pilot measured 1.8 ms per optimisation step; the full protocol costs 9–13 min per model on one CPU core. |
| D-14 | COVID incidence standardised with the in-sample mean and std; population log-standardised; mobility weights log-standardised per layer. | The authors use a `BatchNormalizer` with the same role; a fixed, documented scaling lets us report forecasts in cases. An earlier run that divided by the mean national incidence only gave $r = 0.94 / 0.93$ for the GNN; standardising improved the in-sample fit to 0.98. |
| D-15 | COVID validation: 20 % of nodes per day drawn $\propto w$; test = last 100 days; $L = 5$ ($7$ for KP-GNN); $\lambda = 0.5$ ($0$ for KP-GNN); weight decay $10^{-4}$ ($10^{-5}$); 200 epochs, lr halved every 20. | Exactly the paper's “Training” paragraph. |
| D-16 | A naive persistence forecast added to Table 3. | Not in the paper; added as an honest yardstick for one-step-ahead $r$. |
| D-17 | All figures and tables are produced by the notebooks from their own saved results. | Guarantees every number in this report and in the slides comes from an executed run. |
| D-18 | Every model is trained on a single CPU thread (`torch.set_num_threads(1)`). | Makes every result bit-for-bit reproducible. Multi-threaded runs of the same code are not reproducible even with the same thread count and differ in the fourth decimal of $r$ (Section 8). |

### 7.1 Inconsistency 1: complex-contagion parameters (text vs code vs figures)

The Methods state $(\eta, \beta) = (8, 0.06)$. The released configuration uses $(6, 0.08)$, and the
published Fig. 1b/3b match the latter (peak position $2.82\eta$, recovery level, transition point). We
trained with both and report the code values as the main result because the goal is to reproduce the
published figures; the text values give equally accurate learning ($r = 0.9996$) but a transition at a
different $\langle k\rangle$.

### 7.2 Inconsistency 2: the self-term of Eq. 26

Eq. 26 adds the region's own infection rate $\alpha(i_j, N_j)$ to the imported pressure. The released
code computes the imported pressure only. With the self-term and $R_0 = 8.31$ every seeded region
infects itself fully whatever the network, so the outbreak size cannot drop to zero at low
$\langle k\rangle$, contradicting Fig. 3d. We therefore conclude that the figures were produced without
the self-term, and we implement that version (keeping the printed one as an option).

### 7.3 The metapopulation training set

The text says “10 networks of $|V| = 100$ nodes”; the released launcher says 50 networks of 1000
nodes. Both train to $r = 0.9998$. We adopted the launcher's values for the main run because the
bifurcation diagram depends on how many sparse, early-growth configurations the model has seen, and
we report both.

<div class="pagebreak"></div>

## 8. Limitations, discrepancies and future work

**Discrepancies with the paper (honest list).**

1. *Interacting contagion, BA-trained, absorbing branch (Fig. 3c).* Our GNN leaves the absorbing
   state at $\langle k\rangle \approx 4.3$ instead of $\approx 5.8$ and has a spurious floor of 0.05;
   the paper's panel is near-perfect. The ER-trained model stays extinct up to $\langle k\rangle \approx 5$
   and takes off at 5.25. Probable cause: with 120,343 distinct configurations the BA dataset is thin,
   and the GNN's small error on “almost everyone susceptible” configurations compounds under
   iteration. Remedies to test: longer training, a larger $T$, $\lambda = 1$, or ensembling several seeds.
2. *Spurious prevalence floor* of 0.02–0.08 below the epidemic threshold for all stochastic
   dynamics (the paper shows a smaller version of the same artefact). It comes from
   $\hat\alpha(0) \approx 10^{-3}$ instead of exactly 0; a softmax output can never output an exact 0.
3. *Complex contagion.* The transition is at the right $\langle k\rangle$ but the GNN renders the
   discontinuous, bistable transition as a smooth one: its two branches coincide and pass through the
   middle of the true hysteresis loop (Section 6.3). The endemic prevalence is ≈ 0.05 low above the
   transition.
4. *COVID-19.* Our in-sample $r$ is 0.983 vs 0.9865 and out-of-sample 0.939 vs 0.946; FC and VAR
   generalise somewhat better in our run than in the paper (0.82 / 0.73 vs 0.63 / 0.48). Our dataset is
   aligned differently from the authors' (Section 5.2), we use a fixed standardisation, a single seed
   and a single validation split, so exact agreement is not expected.
5. *Parameter counts* differ from Table 1 (D-03); the metapopulation model is three times smaller
   than the authors' 99,883 parameters yet reaches the same accuracy.

**Run-to-run variance (measured).** The notebooks train every model on a single CPU thread, which
makes a run bit-for-bit reproducible: re-running notebook 02 from an empty `outputs/` directory gives
exactly the same checkpoints (verified for SIS on BA and ER against an independent earlier run of the
same code, $r = 0.999591$ to the last digit). An earlier version of this project trained the same
code with two or three threads; the multi-threaded scatter-add changes the floating-point summation
order and the trajectory drifts. Comparing those runs with the notebooks' (same data, same seed):
complex/BA $r = 0.99970 \to 0.99925$, interacting/BA $0.99919 \to 0.99934$, interacting/ER
$0.99985 \to 0.99976$, metapopulation/ER $0.99984 \to 0.99986$, COVID GNN $0.981/0.934 \to
0.983/0.939$; the baselines without a scatter-add (IND, FC, KP-GNN, VAR, metapopulation model)
reproduced to every digit. Repeating a multi-threaded run with the *same* thread count did **not**
reproduce it either (complex/BA: 0.99970 vs 0.99954). The bifurcation diagrams are the most sensitive
observable: the complex-contagion model from the multi-threaded run showed a narrow bistable window
where the single-threaded one shows a smooth transition (Section 6.3). The lesson: a global $r$ of
0.9995 hides differences in the learned probabilities of a few percent that become visible once the
model is iterated as a simulator, so bifurcation diagrams from a single training run carry a
run-to-run uncertainty of several hundredths in prevalence. Multi-seed averaging is the obvious remedy
(Future work).

**Limitations of the study.** One training seed per model (the paper does not report seeds either);
no uncertainty estimates on $r$; bifurcation sweeps with 5 networks per point; the COVID experiment
uses a single train/validation split and does not tune anything; attention coefficients were not
analysed (paper's Supplementary Information); the authors' supplementary experiments (network-size
and data-size scans, resampling time, alternative GNN layers) were not reproduced beyond our two
small ablations.

**Future work.** (i) Multi-seed runs with confidence intervals; (ii) ensembling or temperature
calibration to remove the spurious floor; (iii) multi-step (recursive) COVID forecasts and a
day-of-week feature, since the data show a strong weekly pattern (weekend incidence is ≈ 30 % lower);
(iv) using the attention coefficients $a_{ij}$ to test whether the mobility layers carry signal
(the IND ≈ GNN result suggests they do not during confinement); (v) applying the method to other
dynamics (SIR, threshold models, voter models) and to real contact networks; (vi) a learned
*continuous-time* variant.

<div class="pagebreak"></div>

## 9. Conclusion

We replicated the central claims of Murphy, Laurence & Allard (2021) with an independent PyTorch
implementation and freshly generated data: a GNN with an unnormalised, logistic-weighted attention sum
learns the local rules of simple, complex, interacting and metapopulation contagion dynamics to
$r \ge 0.9992$, beats per-configuration maximum likelihood wherever configurations are rare,
transfers to unseen Poisson networks well enough to reproduce the continuous transitions and the
location of the discontinuous ones (their bistable windows are not reproduced, and the interacting
dynamics trained on BA leaves the absorbing state too early), and
forecasts Spanish provincial COVID-19 incidence as well as the best baseline while a GCN-style model,
a fully connected model and a VAR fail to generalise. Along the way we found and documented two
text-vs-code inconsistencies in the original work and three defects in its released processed dataset,
and we confirmed by ablation that the *sum* aggregation is what makes the architecture work.

<div class="pagebreak"></div>

## 10. Glossary

Absorbing state
:   The state with no infected node; once reached, a stochastic contagion never leaves it.

Attention coefficient $a_{ij}$
:   Learned scalar in $(0,1)$ weighting the message from neighbour $j$ to node $i$ (Eq. 11).

Barabási–Albert (BA) network
:   Random network grown by preferential attachment; heavy-tailed degree distribution $P(k)\sim k^{-3}$.

Bifurcation diagram
:   Plot of a long-time observable (prevalence, outbreak size) against a control parameter ($\langle k\rangle$ here).

Bistability / hysteresis
:   Two stable long-time states coexist; which one is reached depends on the initial condition.

Complex contagion
:   Contagion whose per-step infection probability is not an independent-contact function of $\ell$.

Configuration (local)
:   The pair $(x_i, \ell_i)$: a node's state and the counts of its neighbours in each state.

Cross-entropy
:   $-\sum_m y_m\log\hat y_m$; minimised when the predicted distribution equals the target distribution.

Degree $k_i$, average degree $\langle k\rangle$
:   Number of neighbours of node $i$; its mean over the network.

Erdős–Rényi (ER) network
:   $G(N,M)$ with $M$ uniformly random edges; homogeneous (Poisson-like) degrees.

GAT / GNN
:   Graph attention network / graph neural network: neural networks whose layers aggregate neighbour features along edges.

Importance sampling
:   Re-weighting samples from one distribution to estimate an expectation under another.

Incidence
:   Number of new cases per day.

IND / FC / KP-GNN / VAR
:   COVID baselines: independent nodes; fully connected learned interaction; Kapoor et al. GCN model; vector auto-regression.

$\lambda$
:   Exponent relaxing the importance weights $w \propto \rho^{-\lambda}$ ($0$ = uniform, $1$ = full importance sampling).

Metapopulation
:   Model whose nodes are regions holding many individuals, coupled by mobility flows.

MLE (maximum-likelihood estimate)
:   Empirical transition frequency per configuration; the model-free baseline.

Outbreak size
:   Final fraction of recovered individuals in an SIR process.

Pearson $r$
:   Linear correlation between predictions and targets; $1-r$ is used as an error.

Prevalence
:   Fraction of nodes infected (by at least one disease) in the stationary state.

RAdam
:   Rectified Adam optimiser (Liu et al. 2019), Adam with a variance-rectified adaptive learning rate.

Resampling time $t_s$
:   Number of steps after which the simulated state is re-initialised during data generation.

SIS / SIR
:   Susceptible–infected–susceptible / –recovered compartmental models.

Softmax / logistic
:   $e^{x_m}/\sum_n e^{x_n}$ (probability vector) / $1/(1+e^{-x})$ (scalar in $(0,1)$).

<div class="pagebreak"></div>

## 11. Likely viva questions and model answers

**1. What problem does the paper solve, in one sentence?**
It learns the *local* rule by which a node's next state depends on its own state and its neighbours' states, directly from time series on a known network, using a GNN, so that the learned rule can be simulated on any network.

**2. Why a GNN rather than, say, a big MLP on the whole network state?**
Because the true dynamics is local and permutation-invariant: the same function $f$ is applied at every node to its neighbourhood. A GNN has exactly this structure, so it has a fixed number of parameters independent of $N$, shares every sample across all nodes, and transfers to networks of different size and shape. An MLP on the full state would have to learn one function per node and could not be moved to a new network. Our FC baseline on COVID (178,715 parameters, out-of-sample $r = 0.80$ vs 0.93) shows the over-fitting this causes.

**3. What is special about the paper's attention mechanism compared with GAT?**
Two things: the coefficient $a_{ij} = \sigma(A(\xi_i)+B(\xi_j)+C(\psi_{ij}))$ is a logistic per edge instead of a softmax over the neighbours, and the aggregation is an *unnormalised sum* $\nu_i = \xi_i + \sum_j a_{ij}\xi_j$ rather than a weighted average. An average only knows the *fraction* of infected neighbours; the SIS infection probability depends on their *number*. Our ablation with a normalised mean drops $r$ from 0.9996 to 0.80 on SIS.

**4. Why are the targets noisy, and how can the model still learn the probabilities?**
For a stochastic dynamics we observe only the realised next state $\tilde y$ (one-hot), not the probability vector $y$. Minimising cross-entropy against one-hot samples is maximum likelihood; since $\mathbb E[\tilde y] = y$, the minimiser over many samples is $\hat y = y$. More data reduces the noise; this is why the paper trains on $T = 10^4$ snapshots.

**5. Explain the importance weights. What happens at $\lambda = 0$ and $\lambda = 1$?**
$w_i(t) \propto \rho(k_i, x_i, \ell_i)^{-\lambda}$ where $\rho$ is the empirical frequency of the configuration. $\lambda = 0$ gives the plain average (common configurations dominate); $\lambda = 1$ is full importance sampling, equivalent to a uniform distribution over configurations (rare hub configurations count as much as common ones). The paper uses 0.5 as a compromise; in our ablation all three values gave $r \ge 0.9996$, with $\lambda = 1$ slightly best on hubs.

**6. How is the validation set built and why that way?**
At every time step a few nodes are drawn with probability proportional to their importance weight and removed from the training loss. Drawing $\propto w$ makes the validation set emphasise rare configurations, so model selection does not just reward fitting the common ones.

**7. What is the MLE baseline and why does the GNN beat it on BA networks?**
The MLE estimates each transition probability as the fraction of observed transitions for that exact configuration. With 1,489 (SIS) to 120,343 (interacting) distinct configurations on a BA network and $10^7$ samples, many configurations are seen a handful of times, so the MLE is noisy ($r_{\text{MLE}} = 0.72$ for interacting-BA vs $0.99919$ for the GNN). The GNN shares parameters, so every sample improves all predictions, and it can interpolate to configurations never seen. On ER networks (156–5,452 configurations) the MLE is as good as the GNN.

**8. Why does training on BA networks help generalisation?**
Heterogeneous degrees expose the model to neighbourhoods from $k = 2$ to 91. The ER-trained model has never seen $k > 11$; its error curve simply stops there, and when used as a simulator on dense or sparse unseen networks it has to extrapolate.

**9. How is a bifurcation diagram obtained from the trained GNN?**
The GNN outputs transition probabilities; we sample the next state from them, exactly as for the true dynamics, on a Poisson network with a given $\langle k\rangle$, for 1000 steps, re-seeding one infected node whenever the process dies, and average the prevalence over the second half. We do this for 30 values of $\langle k\rangle$, continuing each run from the stationary state of the previous one (increasing $\langle k\rangle$ from the absorbing side, decreasing it from the fully infected side) to trace both branches.

**10. What do your bifurcation diagrams show and where do they fail?**
SIS: continuous transition at $\langle k\rangle \approx 2.3$ reproduced (mean error 0.006). Metapopulation: outbreak size vs $\langle k\rangle$ reproduced (error 0.008). Complex: the transition is at the right $\langle k\rangle$ (≈ 4.1–4.3) but the GNN makes it smooth and loses the bistability (its two branches coincide inside the true hysteresis loop). Interacting, BA-trained: the epidemic branch is right but the absorbing branch takes off at ≈ 4.3 instead of 5.8; the ER-trained model does much better (take-off at 5.25). All GNNs show a small spurious prevalence floor (0.02–0.08) below threshold because $\hat\alpha(0) \approx 10^{-3}$ instead of 0.

**11. Why is the SIS transition continuous and the complex one discontinuous?**
In SIS the infection probability grows linearly for small $\ell$, so an infinitesimal seed grows or decays smoothly: the endemic branch emerges continuously from zero. The Planck function is $\propto\ell^3$ for small $\ell$: a small seed cannot sustain itself (a node with one infected neighbour is infected with probability 0.018 and recovers with 0.08), but a large infected population can, so the endemic state appears abruptly and coexists with the absorbing one over a window of $\langle k\rangle$ — bistability and hysteresis.

**12. What are the two inconsistencies you found between the paper and its code?**
(a) Complex-contagion parameters: Methods say $(\eta,\beta) = (8, 0.06)$, the code uses $(6, 0.08)$, and the published figures match the code (peak of Fig. 1b at $\ell \approx 17 = 2.82\times6$, transition of Fig. 3b at $\langle k\rangle \approx 4$). (b) Eq. 26 of the metapopulation dynamics contains a within-region infection term that the code does not implement; with it, an isolated region with $R_0 = 8.31$ would infect itself completely and Fig. 3d could not go to zero.

**13. What was wrong with the released COVID-19 dataset?**
The processed h5 file's 52 time-series columns are in order of appearance of the ISO codes in the raw CSV, which includes the pseudo-province `NC` and drops Zamora; the columns are in ISO order while the mobility network nodes are in INE order, so 49 of 52 nodes are mismatched; and the population array is a copy of the cases. We rebuilt the dataset from the raw files with an explicit ISO→INE table.

**14. Why does IND perform as well as the GNN on COVID-19? Is the GNN useless there?**
Over a period of confinement the provincial case counts were driven mainly by within-province processes, so a model that ignores the mobility network loses nothing. The result shows the GNN is *robust*: it does not over-fit the spurious edges (unlike FC, whose free interactions over-fit and collapse out of sample). Note also that one-step-ahead daily incidence is highly autocorrelated — persistence alone gives $r = 0.937$, the GNN 0.939 — so the task is a weak discriminator; multi-step forecasts would separate the models better.

**15. Why does KP-GNN fail?**
It aggregates with a normalised GCN operator, $D^{-1/2}(A+I)D^{-1/2}$, on a thresholded network with up to 32 neighbours per node; each province's own history is averaged with those of ~32 others and its identity is lost, so the per-province fit is poor ($r = 0.43$) even though the national total is predicted well ($r = 0.96$). This is the same averaging problem as in Q3.

**16. Why does the mechanistic metapopulation model over-estimate by two orders of magnitude?**
Its parameters $(R_0 = 2.5, \tau_r = 7.5)$ describe unmitigated transmission; the data cover a period with lockdowns, masks and distancing, so the effective reproduction number was near 1. A fixed-parameter model has no way to represent that; the GNN learns the effective dynamics from the data (the paper's point about complementarity).

**17. How did you make sure every number is real and reproducible?**
Every notebook saves what it computes (datasets, trained models, per-configuration predictions, sweeps) and the figures and tables are produced from those files only; all seeds are fixed and training is single-threaded, so re-running the notebooks from an empty `outputs/` folder reproduces every checkpoint bit-for-bit (verified for the SIS models against an independent earlier run of the same code). Multi-threaded runs of the same code are *not* reproducible and differ in the fourth decimal of $r$ — which is why we insist on one thread.

**18. What did you simplify and what would it take to remove the simplifications?**
30 instead of 50–60 points in the bifurcation sweeps and $G(N,p)$ instead of a configuration model (change two settings in notebook 04); one seed per model (loop over seeds, ≈ 1.5 h per seed for the synthetic models); KDE importance weights for COVID unconditioned on degree because there are only 52 nodes. Nothing in the architecture or the training protocol was reduced.

**19. If you had one more week, what would you do first?**
Fix the absorbing branch of the interacting contagion and the lost bistability of the complex contagion: train with $\lambda = 1$ and more epochs, average several seeds, then re-run the sweeps. These are the places where our replication is qualitatively weaker than the paper, and the run-to-run comparison in Section 8 shows that exactly these features are the most sensitive to small differences in the learned probabilities.

**20. What is the broader lesson of the paper?**
Deep learning can complement mechanistic modelling: instead of guessing mechanisms and fitting a few parameters, one can learn an *effective* local mechanism from data with minimal assumptions (locality, time invariance), then use the learned model as a “numerical Petri dish” to explore interventions, network changes and phase transitions that the data never showed.

<div class="pagebreak"></div>

## 12. References

1. C. Murphy, E. Laurence, A. Allard. *Deep learning of contagion dynamics on complex networks.* Nature Communications 12, 4720 (2021). https://doi.org/10.1038/s41467-021-24732-2
2. C. Murphy, E. Laurence, A. Allard. *DynamicaLab/code-dynalearn* (software). Zenodo, https://doi.org/10.5281/zenodo.4974521 ; https://github.com/DynamicaLab/code-dynalearn
3. C. Murphy, E. Laurence, A. Allard. *DynamicaLab/data-dynalearn* (dataset). Zenodo, https://doi.org/10.5281/zenodo.5015063 ; https://github.com/DynamicaLab/data-dynalearn
4. P. Veličković et al. *Graph Attention Networks.* ICLR 2018. arXiv:1710.10903
5. T. N. Kipf, M. Welling. *Semi-supervised classification with graph convolutional networks.* ICLR 2017. arXiv:1609.02907
6. K. Xu, W. Hu, J. Leskovec, S. Jegelka. *How powerful are graph neural networks?* ICLR 2019. arXiv:1810.00826
7. L. Liu et al. *On the variance of the adaptive learning rate and beyond* (RAdam). ICLR 2020. arXiv:1908.03265
8. A. Kapoor et al. *Examining COVID-19 forecasting using spatio-temporal graph neural networks.* arXiv:2007.03113 (2020)
9. R. Pastor-Satorras, C. Castellano, P. Van Mieghem, A. Vespignani. *Epidemic processes in complex networks.* Rev. Mod. Phys. 87, 925 (2015)
10. V. Colizza, R. Pastor-Satorras, A. Vespignani. *Reaction–diffusion processes and metapopulation models in heterogeneous networks.* Nature Physics 3, 276 (2007)
11. A. Aleta, Y. Moreno. *Evaluation of the potential incidence of COVID-19 and effectiveness of containment measures in Spain.* BMC Medicine 18, 157 (2020)
12. A.-L. Barabási. *Network Science.* Cambridge University Press (2016)
13. R. Y. Rubinstein, D. P. Kroese. *Simulation and the Monte Carlo Method*, 3rd ed. Wiley (2016)
14. Data sources: Centro Nacional de Epidemiología, https://cnecovid.isciii.es ; Instituto Nacional de Estadística, https://www.ine.es ; Ministerio de Transportes, Movilidad y Agenda Urbana, https://observatoriotransporte.mitma.gob.es/estudio-experimental
