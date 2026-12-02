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
