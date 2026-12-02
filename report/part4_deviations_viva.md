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
