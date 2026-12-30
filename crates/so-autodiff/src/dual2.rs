//! Zero-allocation third-order directional derivatives ([`CompiledGraph::eval_third_dir`])
//! via Forward-over-Reverse propagation over unified [`Dual2`] (`= HyperDual`) arithmetic.
//!
//! For any compiled scalar function $f(x)$ and direction vectors $v_1, v_2 \in \mathbb{R}^p$,
//! seeding inputs as $x_k(\varepsilon_1, \varepsilon_2) = x_k + v_{1,k}\varepsilon_1 + v_{2,k}\varepsilon_2$
//! ($\varepsilon_1^2 = \varepsilon_2^2 = 0$, $\varepsilon_1 \varepsilon_2 \ne 0$) and evaluating
//! the reverse-mode gradient sweep in [`Dual2`] arithmetic simultaneously yields:
//! - Primal value $f(x)$,
//! - Exact gradient $\nabla f(x)$,
//! - Exact Hessian-vector products $\nabla^2 f(x) v_1$ and $\nabla^2 f(x) v_2$, and
//! - Exact third-order directional derivative vector
//!   $\bigl(\nabla^3 f(x)[\cdot, v_1, v_2]\bigr)_k = \sum_{i, j} \frac{\partial^3 f}{\partial x_k \partial x_i \partial x_j} v_{1, i} v_{2, j}$.

use so_core::{SoError, SoResult, validate_finite_slice};

pub use crate::dual::Dual2;
use crate::graph::{
    CompiledGraph, CompiledOp, gemv_row_major_into, gemv_row_major_t_into, lower_tri_index,
    lower_tri_len,
};

/// Exact $\frac{1}{2} \ln(2\pi)$.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Pre-allocated workspace for zero-allocation [`CompiledGraph::eval_third_dir`] sweeps.
#[derive(Debug, Clone)]
pub struct ThirdDirWorkspace {
    graph_id: u64,
    vals: Vec<Dual2>,
    adjs: Vec<Dual2>,
    grad: Vec<f64>,
    hvp1: Vec<f64>,
    hvp2: Vec<f64>,
    third_dir: Vec<f64>,
    vec_a: Vec<Dual2>,
    vec_b: Vec<Dual2>,
    chol_l: Vec<Dual2>,
    chol_l_bar: Vec<Dual2>,
    lin_beta: [Vec<f64>; 4],
    lin_grad: [Vec<f64>; 4],
    lin_cache: [Vec<f64>; 4],
}

impl ThirdDirWorkspace {
    /// Current core buffer capacities `(vals, adjs, grad, hvp1, hvp2, third_dir)` for
    /// zero-reallocation verification.
    #[must_use]
    pub fn buffer_capacities(&self) -> (usize, usize, usize, usize, usize, usize) {
        (
            self.vals.capacity(),
            self.adjs.capacity(),
            self.grad.capacity(),
            self.hvp1.capacity(),
            self.hvp2.capacity(),
            self.third_dir.capacity(),
        )
    }
}

/// Output slices borrowed from [`ThirdDirWorkspace`] after [`CompiledGraph::eval_third_dir`].
#[derive(Debug, Clone, Copy)]
pub struct ThirdDirOutput<'a> {
    /// Primal scalar objective value $f(x)$.
    pub value: f64,
    /// Exact gradient $\nabla f(x)$.
    pub grad: &'a [f64],
    /// Exact Hessian-vector product $\nabla^2 f(x)\, v_1$.
    pub hvp1: &'a [f64],
    /// Exact Hessian-vector product $\nabla^2 f(x)\, v_2$.
    pub hvp2: &'a [f64],
    /// Exact third-order directional derivative vector $\nabla^3 f(x)[\cdot, v_1, v_2]$.
    pub third_dir: &'a [f64],
}

impl CompiledGraph {
    /// Allocate a reusable [`ThirdDirWorkspace`] sized once for zero-allocation
    /// [`Self::eval_third_dir`] sweeps.
    #[must_use]
    pub fn new_third_dir_workspace(&self) -> ThirdDirWorkspace {
        let n_nodes = self.nodes.len();
        let n_params = self.param_names.len();
        ThirdDirWorkspace {
            graph_id: self.graph_id,
            vals: vec![Dual2::constant(0.0); n_nodes],
            adjs: vec![Dual2::constant(0.0); n_nodes],
            grad: vec![0.0_f64; n_params],
            hvp1: vec![0.0_f64; n_params],
            hvp2: vec![0.0_f64; n_params],
            third_dir: vec![0.0_f64; n_params],
            vec_a: vec![Dual2::constant(0.0); self.max_vec_dim],
            vec_b: vec![Dual2::constant(0.0); self.max_vec_dim],
            chol_l: vec![Dual2::constant(0.0); self.max_chol_packed],
            chol_l_bar: vec![Dual2::constant(0.0); self.max_chol_packed],
            lin_beta: std::array::from_fn(|_| vec![0.0_f64; self.max_linear_feat]),
            lin_grad: std::array::from_fn(|_| vec![0.0_f64; self.max_linear_feat]),
            lin_cache: std::array::from_fn(|_| vec![0.0_f64; self.linear_cache_len]),
        }
    }

    /// Evaluate value, gradient, both HVPs, and exact third-order directional derivative
    /// $\nabla^3 f(x)[\cdot, v_1, v_2]$ in one $O(|G|)$ [`Dual2`] Forward-over-Reverse sweep
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `ws` belongs to a different graph,
    /// [`SoError::DimensionMismatch`] on vector length mismatch, [`SoError::NonFiniteInput`]
    /// if any input is non-finite, [`SoError::SingularMatrix`] on non-SPD Cholesky nodes,
    /// or [`SoError::NumericalInstability`] if any intermediate or derivative becomes non-finite.
    pub fn eval_third_dir<'a>(
        &self,
        params: &[f64],
        tangent1: &[f64],
        tangent2: &[f64],
        ws: &'a mut ThirdDirWorkspace,
    ) -> SoResult<ThirdDirOutput<'a>> {
        if ws.graph_id != self.graph_id {
            return Err(SoError::InvalidInput(
                "ThirdDirWorkspace was created for a different CompiledGraph".to_owned(),
            ));
        }
        let n_params = self.param_names.len();
        if params.len() != n_params {
            return Err(SoError::DimensionMismatch {
                context: "CompiledGraph::eval_third_dir params".to_owned(),
                expected: n_params,
                actual: params.len(),
            });
        }
        if tangent1.len() != n_params {
            return Err(SoError::DimensionMismatch {
                context: "CompiledGraph::eval_third_dir tangent1".to_owned(),
                expected: n_params,
                actual: tangent1.len(),
            });
        }
        if tangent2.len() != n_params {
            return Err(SoError::DimensionMismatch {
                context: "CompiledGraph::eval_third_dir tangent2".to_owned(),
                expected: n_params,
                actual: tangent2.len(),
            });
        }
        validate_finite_slice("params", params)?;
        validate_finite_slice("tangent1", tangent1)?;
        validate_finite_slice("tangent2", tangent2)?;

        self.forward_dual2(params, tangent1, tangent2, ws)?;
        self.reverse_dual2(ws)?;

        Ok(ThirdDirOutput {
            value: ws.vals[self.output_node].val,
            grad: &ws.grad,
            hvp1: &ws.hvp1,
            hvp2: &ws.hvp2,
            third_dir: &ws.third_dir,
        })
    }

    fn forward_dual2(
        &self,
        params: &[f64],
        tangent1: &[f64],
        tangent2: &[f64],
        ws: &mut ThirdDirWorkspace,
    ) -> SoResult<()> {
        let vals = &mut ws.vals;
        let vec_a = &mut ws.vec_a;
        let chol_l = &mut ws.chol_l;
        let lin_beta = &mut ws.lin_beta;
        let lin_cache = &mut ws.lin_cache;

        for (node_idx, &op) in self.nodes.iter().enumerate() {
            let val = match op {
                CompiledOp::Param(p) => Dual2::new(params[p], tangent1[p], tangent2[p], 0.0),
                CompiledOp::Const(c) => Dual2::constant(c),
                CompiledOp::DataSlot(d) => {
                    let v = self.data_values[d];
                    if !v.is_finite() {
                        return Err(SoError::NonFiniteInput {
                            name: self.data_names[d].clone(),
                            index: 0,
                        });
                    }
                    Dual2::constant(v)
                }
                CompiledOp::Neg(a) => -vals[a],
                CompiledOp::Square(a) => vals[a].square(),
                CompiledOp::Sqrt(a) => {
                    let da = vals[a];
                    if da.val < 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "sqrt of negative value {} at node {node_idx}",
                            da.val
                        )));
                    }
                    da.sqrt()
                }
                CompiledOp::Exp(a) => vals[a].exp(),
                CompiledOp::Ln(a) => {
                    let da = vals[a];
                    if da.val <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ln of non-positive value {} at node {node_idx}",
                            da.val
                        )));
                    }
                    da.ln()
                }
                CompiledOp::Ln1p(a) => {
                    let da = vals[a];
                    if da.val <= -1.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "ln_1p of value {} <= -1 at node {node_idx}",
                            da.val
                        )));
                    }
                    da.ln_1p()
                }
                CompiledOp::PowConst(a, p) => vals[a].powf(p),
                CompiledOp::Sin(a) => vals[a].sin(),
                CompiledOp::Cos(a) => vals[a].cos(),
                CompiledOp::Tanh(a) => vals[a].tanh(),
                CompiledOp::Abs(a) => vals[a].abs(),
                CompiledOp::Softplus(a) => vals[a].softplus(),
                CompiledOp::Expit(a) => vals[a].expit(),
                CompiledOp::Logit(a) => {
                    let da = vals[a];
                    if da.val <= 0.0 || da.val >= 1.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "logit argument {} outside (0, 1) at node {node_idx}",
                            da.val
                        )));
                    }
                    da.logit()
                }
                CompiledOp::Lgamma(a) => vals[a].lgamma(),
                CompiledOp::LogNdtr(a) => vals[a].log_ndtr(),
                CompiledOp::LogNormSf(a) => vals[a].log_norm_sf(),
                CompiledOp::Add(a, b) => vals[a] + vals[b],
                CompiledOp::Sub(a, b) => vals[a] - vals[b],
                CompiledOp::Mul(a, b) => vals[a] * vals[b],
                CompiledOp::Div(a, b) => {
                    let db = vals[b];
                    if db.val == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "division by zero at node {node_idx}"
                        )));
                    }
                    vals[a] / db
                }
                CompiledOp::Pow(a, b) => vals[a].pow(vals[b]),
                CompiledOp::Sum { var_start, len } => {
                    let mut acc = Dual2::constant(0.0);
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        acc += vals[idx];
                    }
                    acc
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let mut max_val = f64::NEG_INFINITY;
                    for &idx in vars {
                        if vals[idx].val > max_val {
                            max_val = vals[idx].val;
                        }
                    }
                    let mut sum_exp = Dual2::constant(0.0);
                    for &idx in vars {
                        sum_exp += (vals[idx] - max_val).exp();
                    }
                    Dual2::constant(max_val) + sum_exp.ln()
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    let mut acc = Dual2::constant(0.0);
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        acc += vals[a] * vals[b];
                    }
                    acc
                }
                CompiledOp::LinearCombination {
                    var_start,
                    weight_start,
                    len,
                } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let weights = &self.f64_pool[weight_start..weight_start + len];
                    let mut acc = Dual2::constant(0.0);
                    for (&v, &w) in vars.iter().zip(weights.iter()) {
                        acc += vals[v] * w;
                    }
                    acc
                }
                CompiledOp::QuadFormInvChol {
                    diff_start,
                    chol_start,
                    dim,
                } => {
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    let packed = lower_tri_len(dim);
                    let chol = &self.f64_pool[chol_start..chol_start + packed];
                    solve_lower_const_chol_dual2(dim, chol, diff_vars, vals, &mut vec_a[..dim]);
                    let mut acc = Dual2::constant(0.0);
                    for &zi in &vec_a[..dim] {
                        acc += zi.square();
                    }
                    acc
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    cholesky_factor_packed_dual2(dim, lower_vars, vals, &mut chol_l[..packed])?;
                    let mut sum_ln = Dual2::constant(0.0);
                    for i in 0..dim {
                        sum_ln += chol_l[lower_tri_index(i, i)].ln();
                    }
                    sum_ln * 2.0
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    cholesky_factor_packed_dual2(dim, lower_vars, vals, &mut chol_l[..packed])?;
                    solve_lower_dual2_chol_dual2(
                        dim,
                        &chol_l[..packed],
                        diff_vars,
                        vals,
                        &mut vec_a[..dim],
                    );
                    let mut acc = Dual2::constant(0.0);
                    for &zi in &vec_a[..dim] {
                        acc += zi.square();
                    }
                    acc
                }
                CompiledOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => {
                    let s = vals[sigma];
                    if s.val <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "normal_logpdf_sum requires sigma > 0, got {}",
                            s.val
                        )));
                    }
                    let nf = n as f64;
                    let d = vals[mu] - y_mean;
                    let q = d.square() * nf + s_yy;
                    let inv_s = s.recip();
                    let inv_s2 = inv_s.square();
                    -(s.ln() + HALF_LN_2PI) * nf - q * inv_s2 * 0.5
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    y_start,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let s = vals[sigma];
                    if s.val <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "linear_normal_logpdf_sum requires sigma > 0, got {}",
                            s.val
                        )));
                    }
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let y_data = &self.f64_pool[y_start..y_start + n_obs];
                    for (j, &b_idx) in beta_vars.iter().enumerate() {
                        let b = vals[b_idx];
                        lin_beta[0][j] = b.val;
                        lin_beta[1][j] = b.d1;
                        lin_beta[2][j] = b.d2;
                        lin_beta[3][j] = b.d12;
                    }
                    for comp in 0..4 {
                        let dst = &mut lin_cache[comp][cache_start..cache_start + n_obs];
                        if comp > 0 && lin_beta[comp][..n_feat].iter().all(|&v| v == 0.0) {
                            dst.fill(0.0);
                        } else {
                            gemv_row_major_into(x_mat, &lin_beta[comp][..n_feat], dst)?;
                        }
                    }
                    let inv_s = s.recip();
                    let mut q_z = Dual2::constant(0.0);
                    for (i, &yi) in y_data.iter().enumerate() {
                        let c_idx = cache_start + i;
                        let eta = Dual2::new(
                            lin_cache[0][c_idx],
                            lin_cache[1][c_idx],
                            lin_cache[2][c_idx],
                            lin_cache[3][c_idx],
                        );
                        let z = (eta - yi) * inv_s;
                        lin_cache[0][c_idx] = z.val;
                        lin_cache[1][c_idx] = z.d1;
                        lin_cache[2][c_idx] = z.d2;
                        lin_cache[3][c_idx] = z.d12;
                        q_z += z.square();
                    }
                    let q_slot = cache_start + n_obs;
                    lin_cache[0][q_slot] = q_z.val;
                    lin_cache[1][q_slot] = q_z.d1;
                    lin_cache[2][q_slot] = q_z.d2;
                    lin_cache[3][q_slot] = q_z.d12;
                    let nf = n_obs as f64;
                    -(s.ln() + HALF_LN_2PI) * nf - q_z * 0.5
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    y_start,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let y_data = &self.f64_pool[y_start..y_start + n_obs];
                    for (j, &b_idx) in beta_vars.iter().enumerate() {
                        let b = vals[b_idx];
                        lin_beta[0][j] = b.val;
                        lin_beta[1][j] = b.d1;
                        lin_beta[2][j] = b.d2;
                        lin_beta[3][j] = b.d12;
                    }
                    for comp in 0..4 {
                        let dst = &mut lin_cache[comp][cache_start..cache_start + n_obs];
                        if comp > 0 && lin_beta[comp][..n_feat].iter().all(|&v| v == 0.0) {
                            dst.fill(0.0);
                        } else {
                            gemv_row_major_into(x_mat, &lin_beta[comp][..n_feat], dst)?;
                        }
                    }
                    let mut ll_sum = Dual2::constant(0.0);
                    for (i, &yi) in y_data.iter().enumerate() {
                        let c_idx = cache_start + i;
                        let eta = Dual2::new(
                            lin_cache[0][c_idx],
                            lin_cache[1][c_idx],
                            lin_cache[2][c_idx],
                            lin_cache[3][c_idx],
                        );
                        let (ll_i, resid_i) = bernoulli_logit_logpmf_and_resid_dual2(eta, yi);
                        ll_sum += ll_i;
                        lin_cache[0][c_idx] = resid_i.val;
                        lin_cache[1][c_idx] = resid_i.d1;
                        lin_cache[2][c_idx] = resid_i.d2;
                        lin_cache[3][c_idx] = resid_i.d12;
                    }
                    ll_sum
                }
                CompiledOp::OdeRk45Solve { .. } | CompiledOp::OdeRk45Extract { .. } => {
                    return Err(SoError::UnsupportedOperation(
                        "third-order Dual2 contraction through GraphBuilder::ode_rk45 is not supported"
                            .to_owned(),
                    ));
                }
            };

            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite Dual2 forward value at compiled node {node_idx}"
                )));
            }
            vals[node_idx] = val;
        }
        Ok(())
    }

    fn reverse_dual2(&self, ws: &mut ThirdDirWorkspace) -> SoResult<()> {
        ws.adjs.fill(Dual2::constant(0.0));
        ws.grad.fill(0.0);
        ws.hvp1.fill(0.0);
        ws.hvp2.fill(0.0);
        ws.third_dir.fill(0.0);
        ws.adjs[self.output_node] = Dual2::constant(1.0);

        let vals = &ws.vals;
        let adjs = &mut ws.adjs;
        let grad = &mut ws.grad;
        let hvp1 = &mut ws.hvp1;
        let hvp2 = &mut ws.hvp2;
        let third_dir = &mut ws.third_dir;
        let vec_a = &mut ws.vec_a;
        let vec_b = &mut ws.vec_b;
        let chol_l = &mut ws.chol_l;
        let chol_l_bar = &mut ws.chol_l_bar;
        let lin_grad = &mut ws.lin_grad;
        let lin_cache = &ws.lin_cache;

        for node_idx in (0..self.nodes.len()).rev() {
            let adj = adjs[node_idx];
            if adj.is_zero() {
                continue;
            }
            let dy = vals[node_idx];
            match self.nodes[node_idx] {
                CompiledOp::Param(p) => {
                    grad[p] += adj.val;
                    hvp1[p] += adj.d1;
                    hvp2[p] += adj.d2;
                    third_dir[p] += adj.d12;
                }
                CompiledOp::Const(_) | CompiledOp::DataSlot(_) => {}
                CompiledOp::Neg(a) => {
                    adjs[a] -= adj;
                }
                CompiledOp::Square(a) => {
                    adjs[a] += adj * (vals[a] * 2.0);
                }
                CompiledOp::Sqrt(a) => {
                    if dy.val == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "non-finite derivative of sqrt(0) at node {node_idx}"
                        )));
                    }
                    adjs[a] += adj / (dy * 2.0);
                }
                CompiledOp::Exp(a) => {
                    adjs[a] += adj * dy;
                }
                CompiledOp::Ln(a) => {
                    adjs[a] += adj / vals[a];
                }
                CompiledOp::Ln1p(a) => {
                    adjs[a] += adj / (vals[a] + 1.0);
                }
                CompiledOp::PowConst(a, p) => {
                    if p == 1.0 {
                        adjs[a] += adj;
                    } else if p == 2.0 {
                        adjs[a] += adj * (vals[a] * 2.0);
                    } else if p != 0.0 {
                        adjs[a] += adj * (vals[a].powf(p - 1.0) * p);
                    }
                }
                CompiledOp::Sin(a) => {
                    adjs[a] += adj * vals[a].cos();
                }
                CompiledOp::Cos(a) => {
                    adjs[a] -= adj * vals[a].sin();
                }
                CompiledOp::Tanh(a) => {
                    adjs[a] += adj * vals[a].sech_sq_val();
                }
                CompiledOp::Abs(a) => {
                    let va = vals[a].val;
                    if va > 0.0 {
                        adjs[a] += adj;
                    } else if va < 0.0 {
                        adjs[a] -= adj;
                    }
                }
                CompiledOp::Softplus(a) => {
                    adjs[a] += adj * vals[a].expit();
                }
                CompiledOp::Expit(a) => {
                    adjs[a] += adj * (dy * (-vals[a]).expit());
                }
                CompiledOp::Logit(a) => {
                    let da = vals[a];
                    adjs[a] += adj / (da * (1.0 - da));
                }
                CompiledOp::Lgamma(a) => {
                    adjs[a] += adj * vals[a].digamma();
                }
                CompiledOp::LogNdtr(a) => {
                    adjs[a] += adj * vals[a].log_ndtr_deriv_val();
                }
                CompiledOp::LogNormSf(a) => {
                    adjs[a] += adj * vals[a].log_norm_sf_deriv_val();
                }
                CompiledOp::Add(a, b) => {
                    adjs[a] += adj;
                    adjs[b] += adj;
                }
                CompiledOp::Sub(a, b) => {
                    adjs[a] += adj;
                    adjs[b] -= adj;
                }
                CompiledOp::Mul(a, b) => {
                    adjs[a] += adj * vals[b];
                    adjs[b] += adj * vals[a];
                }
                CompiledOp::Div(a, b) => {
                    let inv_b = vals[b].recip();
                    adjs[a] += adj * inv_b;
                    adjs[b] -= adj * (dy * inv_b);
                }
                CompiledOp::Pow(a, b) => {
                    let da = vals[a];
                    let db = vals[b];
                    if !db.is_zero() {
                        adjs[a] += adj * (db * da.pow(db - 1.0));
                    }
                    if !(dy.is_zero() && da.val == 0.0) {
                        adjs[b] += adj * (dy * da.ln());
                    }
                }
                CompiledOp::Sum { var_start, len } => {
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        adjs[idx] += adj;
                    }
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    for &idx in &self.var_pool[var_start..var_start + len] {
                        adjs[idx] += adj * (vals[idx] - dy).exp();
                    }
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        adjs[a] += adj * vals[b];
                        adjs[b] += adj * vals[a];
                    }
                }
                CompiledOp::LinearCombination {
                    var_start,
                    weight_start,
                    len,
                } => {
                    let vars = &self.var_pool[var_start..var_start + len];
                    let weights = &self.f64_pool[weight_start..weight_start + len];
                    for (&v, &w) in vars.iter().zip(weights.iter()) {
                        adjs[v] += adj * w;
                    }
                }
                CompiledOp::QuadFormInvChol {
                    diff_start,
                    chol_start,
                    dim,
                } => {
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    let packed = lower_tri_len(dim);
                    let chol = &self.f64_pool[chol_start..chol_start + packed];
                    solve_lower_const_chol_dual2(dim, chol, diff_vars, vals, &mut vec_a[..dim]);
                    vec_b[..dim].copy_from_slice(&vec_a[..dim]);
                    solve_lower_transpose_const_chol_dual2(dim, chol, &mut vec_b[..dim]);
                    let two_adj = adj * 2.0;
                    for (&v_idx, &wi) in diff_vars.iter().zip(vec_b[..dim].iter()) {
                        adjs[v_idx] += two_adj * wi;
                    }
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    cholesky_factor_packed_dual2(dim, lower_vars, vals, &mut chol_l[..packed])?;
                    chol_l_bar[..packed].fill(Dual2::constant(0.0));
                    let two_adj = adj * 2.0;
                    for i in 0..dim {
                        let diag_idx = lower_tri_index(i, i);
                        chol_l_bar[diag_idx] = two_adj / chol_l[diag_idx];
                    }
                    cholesky_pullback_packed_dual2(
                        dim,
                        &chol_l[..packed],
                        &mut chol_l_bar[..packed],
                        lower_vars,
                        adjs,
                    );
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = lower_tri_len(dim);
                    let lower_vars = &self.var_pool[lower_start..lower_start + packed];
                    let diff_vars = &self.var_pool[diff_start..diff_start + dim];
                    cholesky_factor_packed_dual2(dim, lower_vars, vals, &mut chol_l[..packed])?;
                    solve_lower_dual2_chol_dual2(
                        dim,
                        &chol_l[..packed],
                        diff_vars,
                        vals,
                        &mut vec_a[..dim],
                    );
                    let two_adj = adj * 2.0;
                    for (slot, &zi) in vec_b[..dim].iter_mut().zip(vec_a[..dim].iter()) {
                        *slot = two_adj * zi;
                    }
                    solve_lower_transpose_dual2_chol_dual2(
                        dim,
                        &chol_l[..packed],
                        &mut vec_b[..dim],
                    );
                    for (&v_idx, &ui) in diff_vars.iter().zip(vec_b[..dim].iter()) {
                        adjs[v_idx] += ui;
                    }
                    for (i, &ui) in vec_b.iter().enumerate().take(dim) {
                        let row_i = i * (i + 1) / 2;
                        for (j, &zj) in vec_a.iter().enumerate().take(i + 1) {
                            chol_l_bar[row_i + j] = -(ui * zj);
                        }
                    }
                    cholesky_pullback_packed_dual2(
                        dim,
                        &chol_l[..packed],
                        &mut chol_l_bar[..packed],
                        lower_vars,
                        adjs,
                    );
                }
                CompiledOp::NormalLogpdfSum {
                    mu,
                    sigma,
                    n,
                    y_mean,
                    s_yy,
                } => {
                    let nf = n as f64;
                    let d = vals[mu] - y_mean;
                    let q = d.square() * nf + s_yy;
                    let inv_s = vals[sigma].recip();
                    let inv_s2 = inv_s.square();
                    adjs[mu] -= adj * d * inv_s2 * nf;
                    adjs[sigma] += adj * (q * inv_s2 - nf) * inv_s;
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    y_start: _,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    let s = vals[sigma];
                    let inv_s = s.recip();
                    for comp in 0..4 {
                        let z_c = &lin_cache[comp][cache_start..cache_start + n_obs];
                        let g_c = &mut lin_grad[comp][..n_feat];
                        if comp > 0 && z_c.iter().all(|&v| v == 0.0) {
                            g_c.fill(0.0);
                        } else {
                            gemv_row_major_t_into(x_mat, 1.0, z_c, g_c)?;
                        }
                    }
                    let neg_adj_inv_s = -(adj * inv_s);
                    for (j, &b_idx) in beta_vars.iter().enumerate() {
                        let g_j = Dual2::new(
                            lin_grad[0][j],
                            lin_grad[1][j],
                            lin_grad[2][j],
                            lin_grad[3][j],
                        );
                        adjs[b_idx] += neg_adj_inv_s * g_j;
                    }
                    let q_slot = cache_start + n_obs;
                    let q_z = Dual2::new(
                        lin_cache[0][q_slot],
                        lin_cache[1][q_slot],
                        lin_cache[2][q_slot],
                        lin_cache[3][q_slot],
                    );
                    let nf = n_obs as f64;
                    adjs[sigma] += (adj * (q_z - nf)) * inv_s;
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    y_start: _,
                    cache_start,
                    n_obs,
                    n_feat,
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_mat = &self.prevalidated_mats[x_mat_idx];
                    for comp in 0..4 {
                        let r_c = &lin_cache[comp][cache_start..cache_start + n_obs];
                        let g_c = &mut lin_grad[comp][..n_feat];
                        if comp > 0 && r_c.iter().all(|&v| v == 0.0) {
                            g_c.fill(0.0);
                        } else {
                            gemv_row_major_t_into(x_mat, 1.0, r_c, g_c)?;
                        }
                    }
                    for (j, &b_idx) in beta_vars.iter().enumerate() {
                        let g_j = Dual2::new(
                            lin_grad[0][j],
                            lin_grad[1][j],
                            lin_grad[2][j],
                            lin_grad[3][j],
                        );
                        adjs[b_idx] += adj * g_j;
                    }
                }
                CompiledOp::OdeRk45Solve { .. } | CompiledOp::OdeRk45Extract { .. } => {
                    return Err(SoError::UnsupportedOperation(
                        "third-order Dual2 contraction through GraphBuilder::ode_rk45 is not supported"
                            .to_owned(),
                    ));
                }
            }
        }

        for idx in 0..grad.len() {
            if !grad[idx].is_finite()
                || !hvp1[idx].is_finite()
                || !hvp2[idx].is_finite()
                || !third_dir[idx].is_finite()
            {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite Dual2 derivative entry at parameter index {idx}"
                )));
            }
        }
        Ok(())
    }
}

#[inline]
fn bernoulli_logit_logpmf_and_resid_dual2(eta: Dual2, y: f64) -> (Dual2, Dual2) {
    let a = eta.val.abs();
    let (sp_tail, p, q, pq) = if a > 37.0 {
        if a > 746.0 {
            if eta.val >= 0.0 {
                (0.0, 1.0, 0.0, 0.0)
            } else {
                (0.0, 0.0, 1.0, 0.0)
            }
        } else {
            let e = (-a).exp();
            if eta.val >= 0.0 {
                (e, 1.0 - e, e, e)
            } else {
                (e, e, 1.0 - e, e)
            }
        }
    } else {
        let e = (-a).exp();
        let inv = 1.0 / (1.0 + e);
        let tail = e * inv;
        let pq = tail * inv;
        if eta.val >= 0.0 {
            (e.ln_1p(), inv, tail, pq)
        } else {
            (e.ln_1p(), tail, inv, pq)
        }
    };
    let non_neg = eta.val >= 0.0;
    let coeff = if non_neg { y - 1.0 } else { y };
    let ll_val = coeff * eta.val - sp_tail;
    let resid_val = if non_neg { coeff + q } else { coeff - p };
    let ll = eta.chain_univariate(ll_val, resid_val, -pq);
    let resid = eta.chain_univariate(resid_val, -pq, -pq * (q - p));
    (ll, resid)
}

fn solve_lower_const_chol_dual2(
    dim: usize,
    chol: &[f64],
    diff_vars: &[usize],
    vals: &[Dual2],
    z_out: &mut [Dual2],
) {
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        let mut acc = vals[diff_vars[i]];
        for j in 0..i {
            acc -= z_out[j] * chol[row_i + j];
        }
        z_out[i] = acc / chol[row_i + i];
    }
}

fn solve_lower_transpose_const_chol_dual2(dim: usize, chol: &[f64], w_in_out: &mut [Dual2]) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        w_in_out[i] /= chol[row_i + i];
        let wi = w_in_out[i];
        for j in 0..i {
            w_in_out[j] -= wi * chol[row_i + j];
        }
    }
}

fn solve_lower_dual2_chol_dual2(
    dim: usize,
    chol: &[Dual2],
    diff_vars: &[usize],
    vals: &[Dual2],
    z_out: &mut [Dual2],
) {
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        let mut acc = vals[diff_vars[i]];
        for j in 0..i {
            acc -= chol[row_i + j] * z_out[j];
        }
        z_out[i] = acc / chol[row_i + i];
    }
}

fn solve_lower_transpose_dual2_chol_dual2(dim: usize, chol: &[Dual2], w_in_out: &mut [Dual2]) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        w_in_out[i] /= chol[row_i + i];
        let wi = w_in_out[i];
        for j in 0..i {
            w_in_out[j] -= chol[row_i + j] * wi;
        }
    }
}

fn cholesky_factor_packed_dual2(
    dim: usize,
    lower_vars: &[usize],
    vals: &[Dual2],
    l_out: &mut [Dual2],
) -> SoResult<()> {
    for i in 0..dim {
        let row_i = i * (i + 1) / 2;
        for j in 0..i {
            let row_j = j * (j + 1) / 2;
            let mut sum = vals[lower_vars[row_i + j]];
            for k in 0..j {
                sum -= l_out[row_i + k] * l_out[row_j + k];
            }
            l_out[row_i + j] = sum / l_out[row_j + j];
        }
        let mut diag = vals[lower_vars[row_i + i]];
        for k in 0..i {
            let lik = l_out[row_i + k];
            diag -= lik * lik;
        }
        if !diag.val.is_finite() || diag.val <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "matrix is not symmetric positive definite at Cholesky pivot {i}"
            )));
        }
        l_out[row_i + i] = diag.sqrt();
    }
    Ok(())
}

fn cholesky_pullback_packed_dual2(
    dim: usize,
    l: &[Dual2],
    l_bar: &mut [Dual2],
    lower_vars: &[usize],
    adjs: &mut [Dual2],
) {
    for i in (0..dim).rev() {
        let row_i = i * (i + 1) / 2;
        let l_ii = l[row_i + i];
        let s = l_bar[row_i + i] / (l_ii * 2.0);
        adjs[lower_vars[row_i + i]] += s;
        let neg_two_s = -(s * 2.0);
        for k in 0..i {
            l_bar[row_i + k] += neg_two_s * l[row_i + k];
        }
        for j in (0..i).rev() {
            let row_j = j * (j + 1) / 2;
            let t = l_bar[row_i + j] / l[row_j + j];
            adjs[lower_vars[row_i + j]] += t;
            l_bar[row_j + j] -= t * l[row_i + j];
            for k in 0..j {
                l_bar[row_i + k] -= t * l[row_j + k];
                l_bar[row_j + k] -= t * l[row_i + k];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;
    use so_linalg::mat_from_row_major;

    fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite got={got}, expected={expected}"
        );
        let scale = expected.abs().max(1.0);
        let err = (got - expected).abs();
        assert!(
            err <= tol * scale,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}, tol={:.3e}",
            tol * scale
        );
    }

    #[test]
    fn eval_third_dir_matches_central_fd_of_hvp_and_allocates_zero_bytes() {
        let mut gb = GraphBuilder::new();
        let x = gb.params("x", 3);
        let x0_sq = gb.square(x[0]);
        let t1 = gb.exp(x[0]);
        let t2 = gb.mul(t1, x[1]);
        let t3 = gb.softplus(x[2]);
        let t4 = gb.mul(x0_sq, t3);
        let t5 = gb.tanh(x[1]);
        let c2 = gb.constant(2.5);
        let x2_p = gb.add(x[2], c2);
        let t6 = gb.lgamma(x2_p);
        let t7 = gb.log_ndtr(x[0]);
        let t8 = gb.div(t2, x2_p);
        let x_mat = mat_from_row_major(&[1.0, 0.5, -0.3, 1.0, -0.7, 0.8], 2, 3).unwrap();
        let t9 = gb
            .linear_bernoulli_logit_logpmf_sum(&x, x_mat.as_ref(), &[1.0, 0.0])
            .unwrap();
        let out = gb.sum(&[t2, t4, t5, t6, t7, t8, t9]);
        let graph = gb.compile(out).unwrap();

        let pt = [0.6, -0.4, 0.8];
        let v1 = [0.7, -0.3, 0.5];
        let v2 = [-0.2, 0.9, 0.4];

        let mut ws3 = graph.new_third_dir_workspace();
        let caps_before = ws3.buffer_capacities();
        let out3 = graph.eval_third_dir(&pt, &v1, &v2, &mut ws3).unwrap();
        let val = out3.value;
        let grad = out3.grad.to_vec();
        let hvp1 = out3.hvp1.to_vec();
        let hvp2 = out3.hvp2.to_vec();
        let third = out3.third_dir.to_vec();
        assert_eq!(ws3.buffer_capacities(), caps_before);

        // Check against EvalWorkspace::eval_hvp and 4-point central FD of H(x + t v2) v1.
        let mut ws = graph.new_workspace();
        let (v_ref, g_ref, hv1_ref) = graph.eval_hvp(&pt, &v1, &mut ws).unwrap();
        assert_close(val, v_ref, 1e-14, "val");
        for i in 0..3 {
            assert_close(grad[i], g_ref[i], 1e-14, "grad");
            assert_close(hvp1[i], hv1_ref[i], 1e-14, "hvp1");
        }
        let (_, _, hv2_ref) = graph.eval_hvp(&pt, &v2, &mut ws).unwrap();
        for i in 0..3 {
            assert_close(hvp2[i], hv2_ref[i], 1e-14, "hvp2");
        }

        let h = 1e-4_f64;
        let eval_hv1_at = |step: f64, ws: &mut crate::EvalWorkspace| -> Vec<f64> {
            let p: Vec<f64> = pt
                .iter()
                .zip(v2.iter())
                .map(|(&xi, &di)| xi + step * di)
                .collect();
            graph.eval_hvp(&p, &v1, ws).unwrap().2.to_vec()
        };
        let fp2 = eval_hv1_at(2.0 * h, &mut ws);
        let fp1 = eval_hv1_at(h, &mut ws);
        let fm1 = eval_hv1_at(-h, &mut ws);
        let fm2 = eval_hv1_at(-2.0 * h, &mut ws);
        for i in 0..3 {
            let fd = (-fp2[i] + 8.0 * fp1[i] - 8.0 * fm1[i] + fm2[i]) / (12.0 * h);
            assert_close(third[i], fd, 1e-9, &format!("third_dir[{i}]"));
        }

        // Repeat 50 sweeps to assert zero workspace reallocation.
        for _ in 0..50 {
            let _ = graph.eval_third_dir(&pt, &v1, &v2, &mut ws3).unwrap();
            assert_eq!(ws3.buffer_capacities(), caps_before);
        }
    }

    #[test]
    fn log_ndtr_deriv3_extreme_left_tail_matches_asymptotic() {
        use crate::dual::{log_ndtr_deriv2, log_ndtr_deriv3};

        // S4 regression: exact 60-digit mpmath target at x = -49.9999 (eliminating 8.1e-7 seam jump).
        let exact_49_9999 = 1.592_367_712_891_491_6e-5_f64;
        let got_49_9999 = log_ndtr_deriv3(-49.9999);
        assert!(
            ((got_49_9999 - exact_49_9999) / exact_49_9999).abs() < 1e-13,
            "S4 log_ndtr_deriv3(-49.9999): got={got_49_9999:.17e}, expected={exact_49_9999:.17e}"
        );

        // Smoothness across the -5.5 continued-fraction seam (no jump).
        let left_seam = log_ndtr_deriv3(-5.500_001);
        let right_seam = log_ndtr_deriv3(-5.499_999);
        assert!(
            ((left_seam - right_seam) / left_seam).abs() < 1e-5,
            "seam discontinuity at -5.5: left={left_seam:.16e}, right={right_seam:.16e}"
        );

        // Smooth accuracy across intermediate and extreme tails (including LogNormSf right tail).
        for &t in &[40.0_f64, 50.0, 50.001, 100.0, 1000.0] {
            let got = log_ndtr_deriv3(-t);
            let leading = 2.0 / (t * t * t) - 24.0 / t.powi(5) + 300.0 / t.powi(7);
            assert_close(got, leading, 1e-6, &format!("log_ndtr_deriv3(-{t})"));
            let d2 = log_ndtr_deriv2(-t);
            let d2_lead = -(1.0 - 1.0 / (t * t) + 6.0 / t.powi(4) - 50.0 / t.powi(6));
            assert_close(d2, d2_lead, 1e-9, &format!("log_ndtr_deriv2(-{t})"));
        }

        // Verify both LogNdtr(-49.9999) and LogNormSf(+49.9999) through CompiledGraph::eval_third_dir.
        let mut gb_ndtr = GraphBuilder::new();
        let x1 = gb_ndtr.param("x");
        let o1 = gb_ndtr.log_ndtr(x1);
        let g_ndtr = gb_ndtr.compile(o1).unwrap();
        let mut ws1 = g_ndtr.new_third_dir_workspace();
        let td1 = g_ndtr
            .eval_third_dir(&[-49.9999], &[1.0], &[1.0], &mut ws1)
            .unwrap()
            .third_dir[0];
        assert!(
            ((td1 - exact_49_9999) / exact_49_9999).abs() < 1e-13,
            "S4 eval_third_dir LogNdtr(-49.9999): got={td1:.17e}"
        );

        let mut gb_sf = GraphBuilder::new();
        let x2 = gb_sf.param("x");
        let o2 = gb_sf.log_norm_sf(x2);
        let g_sf = gb_sf.compile(o2).unwrap();
        let mut ws2 = g_sf.new_third_dir_workspace();
        let td2 = g_sf
            .eval_third_dir(&[49.9999], &[1.0], &[1.0], &mut ws2)
            .unwrap()
            .third_dir[0];
        assert!(
            ((td2 - (-exact_49_9999)) / exact_49_9999).abs() < 1e-13,
            "S4 eval_third_dir LogNormSf(+49.9999): got={td2:.17e}"
        );
    }

    #[test]
    fn dual2_type_unity_and_zero_tangent_inf_guard_s2_s3() {
        // S2 regression: Dual2 and HyperDual are the exact same #[repr(C)] Copy type.
        assert_eq!(
            std::any::TypeId::of::<Dual2>(),
            std::any::TypeId::of::<crate::HyperDual>()
        );
        assert_eq!(std::mem::size_of::<Dual2>(), 4 * std::mem::size_of::<f64>());

        // S3 regression: f(x0, x1) = x0^2.5 + x1^2 at (0, 1) with disjoint seeds v1=e0, v2=e1
        // must NOT poison d12 via (+Inf) * 0.0 = NaN.
        let mut gb = GraphBuilder::new();
        let x = gb.params("x", 2);
        let p25 = gb.pow_const(x[0], 2.5);
        let x1_sq = gb.square(x[1]);
        let out = gb.add(p25, x1_sq);
        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_third_dir_workspace();
        let res = graph
            .eval_third_dir(&[0.0, 1.0], &[1.0, 0.0], &[0.0, 1.0], &mut ws)
            .unwrap();
        assert_close(res.value, 1.0, 1e-15, "S3 val");
        assert_eq!(res.grad, &[0.0, 2.0]);
        assert_eq!(res.hvp1, &[0.0, 0.0]);
        assert_eq!(res.hvp2, &[0.0, 2.0]);
        assert_eq!(res.third_dir, &[0.0, 0.0]);

        // Also check direct HyperDual/Dual2::powf(1.5) at val = 0 with disjoint single-direction
        // or pure-d12 seeds (where f2 = +Inf must not poison via (+Inf) * 0.0 = NaN).
        let hd_d1 = Dual2::new(0.0, 1.0, 0.0, 0.0).powf(1.5);
        assert!(hd_d1.is_finite());
        assert_eq!(hd_d1, Dual2::constant(0.0));

        let hd_d12 = Dual2::new(0.0, 0.0, 0.0, 1.0).powf(1.5);
        assert!(hd_d12.is_finite());
        assert_eq!(hd_d12, Dual2::constant(0.0));
    }

    #[test]
    fn eval_third_dir_covers_cholesky_linear_normal_and_remaining_ops() {
        use so_linalg::CholeskySolver;

        let mut gb = GraphBuilder::new();
        let a_low = gb.params("A", lower_tri_len(2)); // 3 params: [0, 1, 2]
        let beta = gb.params("beta", 2); // [3, 4]
        let log_s = gb.param("log_s"); // [5]
        let p = gb.param("p"); // [6] in (0, 1)

        let sigma = gb.exp(log_s);
        let (ld, qf) = gb.cholesky_logdet_and_quad(2, &a_low, &beta).unwrap();

        let sig_mat = mat_from_row_major(&[3.0, 0.5, 0.5, 2.0], 2, 2).unwrap();
        let chol = CholeskySolver::factor(sig_mat.as_ref()).unwrap();
        let qf_fixed = gb.quad_form_inv_chol(&beta, chol.lower_factor()).unwrap();

        let x_mat = mat_from_row_major(&[1.0, 0.4, 1.0, -0.7, 1.0, 1.1], 3, 2).unwrap();
        let ll_norm = gb
            .linear_normal_logpdf_sum(&beta, sigma, x_mat.as_ref(), &[1.2, -0.3, 2.1])
            .unwrap();
        let ll_s = gb
            .normal_logpdf_sum(beta[0], sigma, &[0.5, 1.1, 0.8])
            .unwrap();
        let lse = gb.logsumexp(&beta);
        let dp = gb.dot(&beta, &beta).unwrap();
        let lc = gb.linear_combination(&[1.2, -0.8], &beta).unwrap();
        let s_sin = gb.sin(beta[0]);
        let s_cos = gb.cos(beta[1]);
        let s_pow = gb.pow(sigma, beta[0]);
        let s_pc = gb.pow_const(sigma, 2.3);
        let s_sq = gb.sqrt(sigma);
        let s_ln1p = gb.ln_1p(p);
        let s_expit = gb.expit(beta[0]);
        let s_logit = gb.logit(p);
        let s_sf = gb.log_norm_sf(beta[1]);

        let out = gb.sum(&[
            ld, qf, qf_fixed, ll_norm, ll_s, lse, dp, lc, s_sin, s_cos, s_pow, s_pc, s_sq, s_ln1p,
            s_expit, s_logit, s_sf,
        ]);
        let graph = gb.compile(out).unwrap();

        let pt = [3.5, 0.6, 2.8, 0.5, -0.4, -0.2, 0.35];
        let v1 = [0.2, -0.1, 0.15, 0.4, -0.3, 0.25, 0.05];
        let v2 = [-0.15, 0.2, -0.1, -0.2, 0.35, -0.15, -0.04];

        let mut ws3 = graph.new_third_dir_workspace();
        let third = graph
            .eval_third_dir(&pt, &v1, &v2, &mut ws3)
            .unwrap()
            .third_dir
            .to_vec();

        let mut ws = graph.new_workspace();
        let h = 1e-4_f64;
        let eval_hv1 = |step: f64, ws: &mut crate::EvalWorkspace| -> Vec<f64> {
            let q: Vec<f64> = pt
                .iter()
                .zip(v2.iter())
                .map(|(&xi, &di)| xi + step * di)
                .collect();
            graph.eval_hvp(&q, &v1, ws).unwrap().2.to_vec()
        };
        let fp2 = eval_hv1(2.0 * h, &mut ws);
        let fp1 = eval_hv1(h, &mut ws);
        let fm1 = eval_hv1(-h, &mut ws);
        let fm2 = eval_hv1(-2.0 * h, &mut ws);
        for i in 0..pt.len() {
            let fd = (-fp2[i] + 8.0 * fp1[i] - 8.0 * fm1[i] + fm2[i]) / (12.0 * h);
            assert_close(third[i], fd, 1e-8, &format!("extended ops third_dir[{i}]"));
        }
    }
}
