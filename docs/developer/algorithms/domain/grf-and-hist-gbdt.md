# Generalized Random Forests, Honest Forests & 256-Bin Histogram GBDT

> **Crate:** `so-learners` (built on `so-core`, `so-special`, `so-linalg`, `so-optim`, `so-formula`, `so-reg`)
> **Specification:** [so-learners.md](../../specifications/domain/so-learners.md)
> **Status:** Implemented (Wave 4A)

---

## 1. Problem Statement & Architecture

Modern orthogonal causal inference (Double/Debiased Machine Learning, R-Learner, Causal Forests, TMLE) requires two complementary families of pure-Rust learners:

1. **Flexible, fast, cross-fittable nuisance estimators** implementing uniform object-safe traits (`RegressorFactory`, `ClassifierFactory`)—spanning SVD Ridge, ElasticNet, Penalized Logit, Spline GAMs, Honest Random Forests, and Histogram GBDT.
2. **Adaptive local-moment forests (Generalized Random Forests)** capable of directly targeting heterogeneous structural parameters $\theta(x)$ (CATE, conditional quantiles, LATE under endogeneity) with asymptotically valid pointwise standard errors and confidence intervals.

`so-learners` implements both families natively in 100% pure Rust + Rayon with zero C/C++ ML FFI dependencies and bit-reproducible parallel execution via `so_core::SoRng::split_streams`.

---

## 2. Mathematical Derivations & Numerical Stability

### 2.1 Cancellation-Free Weighted CART Splitting & Honest Empty-Leaf Pruning (`tree.rs`, `forest.rs`)

For a node $P$ with weighted mean $\bar{y}_P = \frac{1}{W_P} \sum_{i \in P} w_i y_i$, direct one-pass variance evaluation $\sum w_i y_i^2 - (\sum w_i y_i)^2 / W$ suffers catastrophic cancellation whenever $|\bar{y}_P| \gg \sigma_P$. Shifting responses by the parent mean, $d_i = y_i - \bar{y}_P$, guarantees $\sum_{i \in P} w_i d_i = 0$ so $S_R = -S_L$ for any candidate split $(L, R)$, yielding the exact, strictly non-negative SSE reduction:

$$\Delta \mathrm{SSE}(L, R) = \frac{S_L^2}{W_L} + \frac{S_R^2}{W_R} = S_L^2 \frac{W_P}{W_L W_R}, \qquad S_L = \sum_{i \in L} w_i (y_i - \bar{y}_P).$$

For Athey–Imbens (2016) honest trees, each without-replacement subsample $S_b$ of size $s$ is split into disjoint structure observations $I_1$ (fraction $h$) and leaf-estimation observations $I_2$ (fraction $1 - h$). After growing tree splits exclusively on $I_1$, observations in $I_2$ are routed to terminal leaves. Walking the flat node array in reverse index order (children strictly precede parents in reverse order) collapses any internal node whose left or right child receives zero $I_2$ observations. This guarantees:
- **Zero target leakage** from $I_1$ into leaf estimates;
- **Zero empty leaves**, ensuring every tree $b$ induces a normalized probability distribution $\sum_i \alpha_{b,i}(x) = 1$ over $I_2$.

Averaging across $B$ trees defines exact sparse forest weights:

$$\alpha_i(x) = \frac{1}{B} \sum_{b=1}^B \frac{w_i \, \mathbb{I}(i \in L_b(x))}{\sum_{j \in L_b(x)} w_j}, \qquad \sum_{i=1}^n \alpha_i(x) = 1, \quad \alpha_i(x) \ge 0.$$

### 2.2 Generalized Random Forests: Orthogonal Gradient Splitting (`grf.rs`)

Following Athey, Tibshirani & Wager (2019), a GRF estimates $\theta(x)$ solving a local weighted estimating equation $\sum_{i=1}^n \alpha_i(x) \psi_{\theta(x), \nu(x)}(O_i) = 0$. Rather than re-solving the full estimating equation inside every candidate split $(C_1, C_2)$ of parent node $P$, GRF computes one-step Newton **gradient pseudo-outcomes** $\rho_i$ at the parent estimate $\hat{\theta}_P$:

1. **Regression Forest:** $\rho_i = Y_i - \bar{Y}_P$.
2. **Causal Forest (Robinson Orthogonalized $(\tilde{Y}_i, \tilde{W}_i)$):** With parent-centered $\delta w_i = \tilde{W}_i - \bar{W}_P$, $\delta y_i = \tilde{Y}_i - \bar{Y}_P$, $S_{ww,P} = \sum_{i \in P} \delta w_i^2$, and parent CATE $\hat{\tau}_P = (\sum_{i \in P} \delta w_i \delta y_i) / S_{ww,P}$:
   $$\rho_i = \frac{\delta w_i \bigl(\delta y_i - \hat{\tau}_P \delta w_i\bigr)}{S_{ww,P} / |P|}.$$
3. **IV Forest (Orthogonalized $(\tilde{Y}_i, \tilde{W}_i, \tilde{Z}_i)$):** With parent-centered $\delta z_i, \delta w_i, \delta y_i$, $S_{zw,P} = \sum_{i \in P} \delta z_i \delta w_i$, and parent local Wald $\hat{\tau}_P = (\sum_{i \in P} \delta z_i \delta y_i) / S_{zw,P}$:
   $$\rho_i = \frac{\delta z_i \bigl(\delta y_i - \hat{\tau}_P \delta w_i\bigr)}{S_{zw,P} / |P|}.$$

Because $\sum_{i \in P} \rho_i = 0$ identically in all three modes, maximizing the ATW (2019) Eq. 11 heterogeneity criterion reduces to:

$$\tilde{\Delta}(C_1, C_2) = \frac{\bigl(\sum_{i \in C_1} \rho_i\bigr)^2}{|C_1|} + \frac{\bigl(\sum_{i \in C_2} \rho_i\bigr)^2}{|C_2|} = \left(\sum_{i \in C_1} \rho_i\right)^2 \left(\frac{1}{|C_1|} + \frac{1}{|C_2|}\right),$$

subject to the leaf-balance constraint $|C_1|, |C_2| \ge \max(\text{min\_node\_size}, \lceil \alpha_{\text{imbalance}} |P| \rceil)$ and non-degenerate child treatment/instrument variation ($S_{ww,C} > 0$ or $S_{zz,C} > 0$).

4. **Quantile Forest (Relabeled Multi-Quantile Splitting):** At parent $P$, responses $Y_i$ are relabeled into discrete ordinal classes $c_i = \sum_{k=1}^K \mathbb{I}(Y_i > \hat{\theta}_{P,k}) \in \{0, \dots, K\}$ defined by parent empirical quantiles $\hat{\theta}_{P,k}$. Candidate splits maximize the multi-class heterogeneity score $\frac{1}{|C_1|} \sum_c n_{C_1,c}^2 + \frac{1}{|C_2|} \sum_c n_{C_2,c}^2$ in $O(K)$ per scan step. Prediction inverts the exact forest-weighted empirical CDF $\hat{F}_x(y) = \sum_{i : Y_i \le y} \alpha_i(x)$ across all requested $\tau$ simultaneously, guaranteeing $\hat{Q}_{\tau_1}(x) \le \hat{Q}_{\tau_2}(x)$ for $\tau_1 \le \tau_2$.

### 2.3 Exact Local Robinson / Wald Prediction & Bootstrap-of-Little-Bags (BLB) Variance

At query point $x$, `GrfCausalForest` solves the exact forest-weighted local Robinson estimating equation (and `GrfIvForest` solves the corresponding local weighted Wald ratio):

$$\hat{\tau}(x) = \frac{\sum_{i=1}^n \alpha_i(x) (\tilde{W}_i - \bar{W}_\alpha(x)) (\tilde{Y}_i - \bar{Y}_\alpha(x))}{\sum_{i=1}^n \alpha_i(x) (\tilde{W}_i - \bar{W}_\alpha(x))^2}, \qquad \hat{\tau}_{\text{IV}}(x) = \frac{\sum_{i=1}^n \alpha_i(x) (\tilde{Z}_i - \bar{Z}_\alpha(x)) (\tilde{Y}_i - \bar{Y}_\alpha(x))}{\sum_{i=1}^n \alpha_i(x) (\tilde{Z}_i - \bar{Z}_\alpha(x)) (\tilde{W}_i - \bar{W}_\alpha(x))}.$$

To compute pointwise standard errors without an $O(n)$ jackknife over all training observations, the $B$ trees are partitioned into $G$ groups (`num_groups`), each of size $\ell_g \ge 2$ sharing a without-replacement half-sample $\mathcal{H}_g$ of size $\lfloor n / 2 \rfloor$. Because finite-population half-sampling has variance factor $(1 - \frac{n/2}{n}) \cdot \frac{n}{n/2} = 1$, the conditional variance across half-sample expectations matches $\operatorname{Var}(\hat{\theta}(x))$ with unit scale.

For each tree $b$, let $\hat{\psi}_b(x)$ be the linearized influence score evaluated at $\hat{\tau}(x)$ (e.g., $\hat{\psi}_b(x) = A(x)^{-1} \sum_{i \in L_b(x)} \alpha_{b,i}(x) (\tilde{W}_i - \bar{W}_\alpha(x))[(\tilde{Y}_i - \bar{Y}_\alpha(x)) - \hat{\tau}(x)(\tilde{W}_i - \bar{W}_\alpha(x))]$), with group mean $\bar{\psi}_g = \frac{1}{\ell_g} \sum_{b \in g} \hat{\psi}_b$. Decomposing total between-group variance and within-group Monte Carlo variance:

$$V_{\text{total}} = \frac{1}{G - 1} \sum_{g=1}^G (\bar{\psi}_g - \bar{\psi})^2, \qquad V_{\text{within}} = \frac{1}{G} \sum_{g=1}^G \frac{1}{\ell_g (\ell_g - 1)} \sum_{b \in g} (\hat{\psi}_b - \bar{\psi}_g)^2,$$

gives the debiased half-sample variance estimator $\widehat{\operatorname{Var}}(\hat{\theta}(x)) = V_{\text{total}} - \frac{G - 1}{G} V_{\text{within}}$ (retaining both the sampling variance and the residual finite-$B$ forest variance $V_{\text{within}} / G$, floored smoothly at $V_{\text{total}} / G$ when Monte Carlo fluctuation yields a non-positive raw difference). Confidence intervals use `so_special::norm_ppf(1.0 - alpha / 2.0)`.

### 2.4 Histogram GBDT Adapter over `arborsum-gbdt` (`gbdt.rs`)

`HistGbdtRegressor` and `HistGbdtClassifier` delegate all tree learning to the pure-Rust, `#![forbid(unsafe_code)]` [`arborsum-gbdt`](https://crates.io/crates/arborsum-gbdt) 0.1.2 engine (histogram quantization, leaf-wise best-first growth, exact second-order Newton gain with L1/L2 regularization, histogram subtraction, monotone bound propagation, and quantile leaf renewal in residual units with `reg_lambda` applied only to split selection). `so-learners` keeps only the statistical adapter contract:

1. **Exact `f64` → `f32` target normalization (regression):** `arborsum` consumes `f32` targets, so the adapter trains on $t_i = (y_i - a)/s$ with anchor $a$ the weighted lower median of the positive-weight training targets (using equilibrated `f32` weights so cumulative sums never overflow) and data scale $s = \max_i |y_i - a|$ (pre-halved only when $\max_i |y_i| > 10^{307}$, preserving subnormals while eliminating near-`f64::MAX` overflow during both normalization and `(shift + d) + d` denormalization), and maps raw margins back in `f64` as $\hat y = a + s\,\hat f$ with explicit finiteness validation. Because $a$ and $s$ are data elements/deviations, $t_i$ is bit-identical (with probability $1 - O(n\,2^{-29})$) under any positive rescaling $y \mapsto c\,y$ and under exactly representable shifts $y \mapsto y + c$; predictions are therefore scale-equivariant to $\le 10^{-11}$ relative error. A power-of-two scale would not suffice: for non-dyadic $c$ the `f32` roundings of $t_i$ and $c\,t_i/2^k$ differ by $\sim 2^{-24}$. Constant targets ($s = 0$) return the exact constant $a$ with zero trees.
2. **Active-row filtering & unit-consistent hyperparameters:** Zero-weight rows (and extreme-dynamic-range weights that underflow to `0.0_f32` after equilibration) are filtered out before holdout splitting, normalization, and binning so validation sets always retain positive total weight and zero-weight rows cannot distort bin quantiles or `min_child_samples`. In normalized units, squared/Huber gradients scale by $1/s$ and observation weights by $c_w$ (`1.0` inside $[10^{-18}, 10^{18}]$, `1 / max(w)` for uniform extreme weights, or a power of two otherwise). The adapter maps $\alpha \mapsto \alpha c_w / s$, $\gamma \mapsto 2\gamma c_w / s^2$ (`arborsum` gains are $-2\Delta J$), $\lambda \mapsto \lambda c_w$, `min_child_weight` $\mapsto$ `min_child_weight` $\cdot c_w$, and Huber $\delta \mapsto \delta / s$ using stepwise division with log-space overflow/underflow fallback; quantile and log-loss gradients are dimensionless, so only $c_w$ applies.
3. **Early stopping with a zero-tree baseline:** A deterministic `SoRng` holdout (stratified for classification) is passed as an `arborsum` `EvalSet`; the adapter treats near ties as equal and ArborSum selects the smallest tree count $k \in \{0, \dots, T\}$ minimizing the holdout loss under a $64\,\varepsilon\,|J^\ast|$ improvement tolerance, including the init-score-only model $k = 0$, and truncates the ensemble to $k$ trees even when patience exceeds the remaining budget. Feature importances are the normalized split gains of the kept trees.
4. **Determinism and threads:** `arborsum` runs with `deterministic = true` (bit-identical across thread counts), on a single thread inside an outer Rayon worker and on the current Rayon budget otherwise.
5. **`max_depth = 0`:** Fits boosted root-only stumps (a boosted constant) by passing depth zero directly to ArborSum.
6. **Matrix layouts:** Training and prediction borrow contiguous row-major and padded column-major inputs. Subsets and unsupported strides require packing. Small row-major predictions write raw margins directly into the output without a pool.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| `RidgeLearner` (SVD GCV) | $O(n p \min(n, p) + K n \min(n, p))$ | $O(n p)$ | `faer` BLAS-3 internals |
| `ElasticNetLearner` / `PenalizedLogitLearner` CV | $O(K_{\text{folds}} K_\lambda n p \cdot I_{\text{CD}})$ | $O(n p)$ | Rayon `par_iter` over CV folds / $\lambda$ grid |
| `DecisionTree` (Exact CART) | $O(p \cdot n \log^2 n)$ | $O(n p + |\text{nodes}|)$ | Sequential per tree |
| `RandomForest` / `Grf*Forest` ($B$ trees) | $O(B \cdot \text{mtry} \cdot s \log^2 s)$ | $O(n p + B \cdot s)$ | Rayon `par_iter` across trees & queries |
| `HistGbdt` ($T$ trees, $L$ leaves, $M$ bins) | $O(T \cdot L \cdot p \cdot (\frac{n}{L} + M))$ (histogram subtraction in `arborsum-gbdt`) | Quantized bins and, for subsets or unsupported strides, $O(n p)$ additional storage | `arborsum` deterministic thread pool (1 thread inside Rayon workers) |

---

## 4. Edge Cases & Degeneracies

- **Constant or binary columns in `SplineGamLearner`:** Columns with 1 unique value are safely skipped; columns with 2–3 unique values pass linearly while continuous columns receive B-spline or natural cubic spline expansions, preventing spline knot degeneracy on mixed tabular matrices.
- **Empty honest leaves (`I_2`):** Bottom-up pruning in `repopulate_honest_leaves` (CART/RF) and `prune_empty_grf_leaves` (GRF) guarantees zero empty leaves and zero `NaN` predictions regardless of tree depth.
- **Weak local treatment / instrument signal in GRF:** Node splitting halts whenever parent or candidate child treatment/instrument variance drops below $10^{-12}$; query-time local Robinson/Wald equations fall back gracefully to the global ATE/LATE if local forest-weighted denominator vanishes.
- **Non-positive finite-sample BLB variance:** When finite-$G$ Monte Carlo noise makes $V_{\text{total}} - \frac{G-1}{G} V_{\text{within}} \le 0$, the BLB variance floors smoothly at $V_{\text{total}} / G$, guaranteeing strictly finite non-negative standard errors.
- **Extreme outliers & response scale in `HistGbdt`:** `Huber` uses the majorization Hessian $h_i = 1$ and `Quantile` refits leaves to the weighted $\tau$-quantile inside `arborsum-gbdt`; because the adapter trains on normalized targets, both are exactly equivariant to the response scale. Weighted fits agree with replicated-row fits to the per-sample `f32` gradient precision of the engine ($\approx 2^{-24}$ relative), not bit-exactly.
