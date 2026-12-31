//! Sparse minimization with affine constraints and Lorentz cones.
use microlp::{ComparisonOp::*, OptimizationDirection::Minimize, Problem, Variable};
use serde::{Deserialize, Serialize};
mod mip;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Var {
    pub cost: f64,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    #[serde(default)]
    pub integer: bool,
}
#[derive(Clone, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub terms: Vec<(usize, f64)>,
    pub rhs: f64,
}
impl Row {
    #[inline]
    pub fn activity(&self, x: &[f64]) -> f64 {
        self.terms.iter().map(|&(j, a)| a * x[j]).sum()
    }
    fn valid(&self, n: usize) -> bool {
        self.rhs.is_finite()
            && self
                .terms
                .iter()
                .all(|&(j, a)| j < n && a.is_finite() && a != 0.)
            && self.terms.windows(2).all(|w| w[0].0 < w[1].0)
    }
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub vars: Vec<Var>,
    #[serde(default)]
    pub le: Vec<Row>,
    #[serde(default)]
    pub eq: Vec<Row>,
    /// Each block requires rhs - A x to lie in a Lorentz cone, axis first.
    #[serde(default)]
    pub soc: Vec<Vec<Row>>,
}
#[derive(Debug, Serialize, Default)]
pub struct Stats {
    pub nodes: usize,
    pub probes: usize,
    pub pump_steps: usize,
    pub gomory: usize,
    pub mir: usize,
    pub clique: usize,
}
#[derive(Debug, Serialize)]
pub struct Solution {
    pub objective: f64,
    pub x: Vec<f64>,
    pub stats: Stats,
}
#[derive(Debug, PartialEq, Serialize)]
pub enum Error {
    InvalidModel,
    Infeasible,
    Unbounded,
    DualInfeasible,
    UnboundedRelaxation,
    Numerical,
    NodeLimit,
}
type Result<T> = std::result::Result<T, Error>;
fn lp_error(e: microlp::Error) -> Error {
    match e {
        microlp::Error::Infeasible => Error::Infeasible,
        microlp::Error::Unbounded => Error::Unbounded,
        _ => Error::Numerical,
    }
}
fn optimal(s: microlp::SolveOutcome) -> Result<microlp::Solution> {
    if !s.is_optimal() {
        return Err(Error::Numerical);
    }
    s.into_solution().map_err(|_| Error::Numerical)
}
impl Model {
    fn validate(&self, integer: bool, cone: bool) -> Result<()> {
        let n = self.vars.len();
        if n == 0
            || (!cone && !self.soc.is_empty())
            || self.soc.iter().any(|c| c.len() < 2)
            || self.vars.iter().any(|v| {
                !v.cost.is_finite()
                    || v.lower.into_iter().chain(v.upper).any(|b| !b.is_finite())
                    || matches!((v.lower,v.upper),(Some(l),Some(u)) if l>u)
                    || (v.integer
                        && (!integer
                            || v.lower.is_none()
                            || v.upper.is_none()
                            || v.lower.unwrap().abs().max(v.upper.unwrap().abs()) >= 2f64.powi(52)))
            })
            || self
                .le
                .iter()
                .chain(&self.eq)
                .chain(self.soc.iter().flatten())
                .any(|r| !r.valid(n))
        {
            return Err(Error::InvalidModel);
        }
        Ok(())
    }
    fn problem(&self) -> (Problem, Vec<Variable>) {
        let mut p = Problem::new(Minimize);
        let vs: Vec<_> = self
            .vars
            .iter()
            .map(|v| {
                p.add_var(
                    v.cost,
                    (
                        v.lower.unwrap_or(f64::NEG_INFINITY),
                        v.upper.unwrap_or(f64::INFINITY),
                    ),
                )
            })
            .collect();
        for (rows, op) in [(&self.le, Le), (&self.eq, Eq)] {
            for r in rows {
                p.add_constraint(r.terms.iter().map(|&(i, a)| (vs[i], a)), op, r.rhs);
            }
        }
        (p, vs)
    }
    fn checked(&self, x: Vec<f64>, stats: Stats) -> Result<Solution> {
        let objective: f64 = self.vars.iter().zip(&x).map(|(v, t)| v.cost * t).sum();
        let tol = 1e-6;
        let violates = |residual: f64| !residual.is_finite() || residual > tol;
        if !objective.is_finite()
            || self.vars.iter().zip(&x).any(|(v, &t)| {
                v.lower.is_some_and(|l| t < l - tol)
                    || v.upper.is_some_and(|u| t > u + tol)
                    || v.integer && t != t.round()
            })
            || self.le.iter().any(|r| violates(r.activity(&x) - r.rhs))
            || self
                .eq
                .iter()
                .any(|r| violates((r.activity(&x) - r.rhs).abs()))
            || self.soc.iter().any(|c| {
                let norm = c[1..]
                    .iter()
                    .fold(0f64, |s, r| s.hypot(r.rhs - r.activity(&x)));
                violates(norm - (c[0].rhs - c[0].activity(&x)))
            })
        {
            return Err(Error::Numerical);
        }
        Ok(Solution {
            objective,
            x,
            stats,
        })
    }
    /// Minimize the linear objective over continuous variables.
    ///
    /// ```
    /// use intlinprog_core::{Model,Row,Var};
    /// let mut m = Model {
    ///     vars: vec![Var {cost: -1., lower: Some(0.), upper: Some(4.), integer: false}],
    ///     le: vec![Row {terms: vec![(0, 2.)], rhs: 5.}],
    ///     eq: vec![], soc: vec![],
    /// };
    /// assert_eq!(m.linprog().unwrap().x, [2.5]);
    /// assert!((m.interior().unwrap().objective + 2.5).abs() < 1e-6);
    /// m.vars[0].integer = true;
    /// let solution = m.intlinprog(100).unwrap();
    /// assert_eq!(solution.x, [2.]);
    /// assert_eq!(solution.stats.gomory, 1);
    /// ```
    pub fn linprog(&self) -> Result<Solution> {
        self.validate(false, false)?;
        if let Some(x) = self.path_cover() {
            return self.checked(x, Stats::default());
        }
        self.simplex_validated()
    }
    /// Force the general sparse simplex even for a path covering model.
    pub fn simplex(&self) -> Result<Solution> {
        self.validate(false, false)?;
        self.simplex_validated()
    }
    fn simplex_validated(&self) -> Result<Solution> {
        let (p, vs) = self.problem();
        let s = optimal(p.solve().map_err(lp_error)?)?;
        self.checked(
            vs.iter().map(|&v| s.var_value(v)).collect(),
            Stats::default(),
        )
    }
    // Prefix value F_i(t) for x_i=t. Store only positive slopes, since the
    // next row minimizes over x_i >= d-t. Reflect breakpoints about d.
    fn path_cover(&self) -> Option<Vec<f64>> {
        let n = self.vars.len();
        if !self.eq.is_empty()
            || self.le.len() + 1 != n
            || self.vars.iter().any(|v| {
                v.lower != Some(0.)
                    || v.upper.is_some()
                    || v.cost < 0.
                    || v.cost.fract() != 0.
                    || v.cost > 2f64.powi(52)
            })
            || self.le.iter().enumerate().any(|(i, r)| {
                r.terms != [(i, -1.), (i + 1, -1.)]
                    || r.rhs > 0.
                    || r.rhs.fract() != 0.
                    || r.rhs < -2f64.powi(52)
            })
        {
            return None;
        }
        let mut x = vec![0.; n];
        let mut slopes = Vec::with_capacity(n);
        let mut next = Vec::with_capacity(n);
        slopes.push((0., self.vars[0].cost));
        for (i, row) in self.le.iter().enumerate() {
            let d = -row.rhs;
            let c = self.vars[i + 1].cost;
            let mut start = 0.;
            next.clear();
            for &(k, s) in slopes.iter().rev() {
                if k >= d {
                    continue;
                }
                if c > s {
                    next.push((start, c - s));
                }
                start = d - k;
            }
            next.push((start, c));
            x[i + 1] = next[0].0;
            std::mem::swap(&mut slopes, &mut next);
        }
        for i in (0..n - 1).rev() {
            x[i] = x[i].max(-self.le[i].rhs - x[i + 1]);
        }
        Some(x)
    }
    pub fn interior(&self) -> Result<Solution> {
        self.validate(false, false)?;
        self.coneprog()
    }
    /// Minimize t subject to ||(3,4)|| <= t.
    ///
    /// ```
    /// use intlinprog_core::{Model,Row,Var};
    /// let m = Model {
    ///     vars: vec![Var {cost: 1., lower: None, upper: None, integer: false}],
    ///     le: vec![], eq: vec![],
    ///     soc: vec![vec![Row {terms: vec![(0,-1.)], rhs: 0.},
    ///                    Row {terms: vec![], rhs: 3.}, Row {terms: vec![], rhs: 4.}]],
    /// };
    /// assert!((m.coneprog().unwrap().objective - 5.).abs() < 1e-6);
    /// ```
    pub fn coneprog(&self) -> Result<Solution> {
        use clarabel::{algebra::CscMatrix, solver::*};
        self.validate(false, true)?;
        let n = self.vars.len();
        let (mut ii, mut jj, mut aa, mut b) = (vec![], vec![], vec![], vec![]);
        let mut cones = vec![];
        let mut push = |terms: &[(usize, f64)], rhs: f64| {
            for &(j, a) in terms {
                ii.push(b.len());
                jj.push(j);
                aa.push(a);
            }
            b.push(rhs);
        };
        if !self.eq.is_empty() {
            cones.push(ZeroConeT(self.eq.len()));
        }
        for r in self.eq.iter().chain(&self.le) {
            push(&r.terms, r.rhs);
        }
        let mut m = self.le.len();
        for (j, v) in self.vars.iter().enumerate() {
            if let Some(l) = v.lower {
                push(&[(j, -1.)], -l);
                m += 1;
            }
            if let Some(u) = v.upper {
                push(&[(j, 1.)], u);
                m += 1;
            }
        }
        if m > 0 {
            cones.push(NonnegativeConeT(m));
        }
        for c in &self.soc {
            cones.push(SecondOrderConeT(c.len()));
            for r in c {
                push(&r.terms, r.rhs);
            }
        }
        let a = CscMatrix::new_from_triplets(b.len(), n, ii, jj, aa);
        let q: Vec<_> = self.vars.iter().map(|v| v.cost).collect();
        let settings = DefaultSettings {
            verbose: false,
            ..Default::default()
        };
        let mut solver =
            DefaultSolver::new(&CscMatrix::zeros((n, n)), &q, &a, &b, &cones, settings)
                .map_err(|_| Error::InvalidModel)?;
        solver.solve();
        match solver.solution.status {
            SolverStatus::Solved => self.checked(solver.solution.x, Stats::default()),
            SolverStatus::PrimalInfeasible => Err(Error::Infeasible),
            SolverStatus::DualInfeasible => Err(Error::DualInfeasible),
            _ => Err(Error::Numerical),
        }
    }
}

/// Reusable value function for min c'x subject to sum(x)=d, 0<=x<=u.
/// The piecewise-linear breakpoints are computed once in merit order.
pub struct Dispatch {
    points: Vec<(f64, f64, f64)>,
}
impl Dispatch {
    pub fn new(mut units: Vec<(f64, f64)>) -> Result<Self> {
        if units.is_empty()
            || units
                .iter()
                .any(|&(c, u)| !c.is_finite() || !u.is_finite() || u <= 0.)
        {
            return Err(Error::InvalidModel);
        }
        units.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut points = Vec::with_capacity(units.len());
        let (mut cap, mut val) = (0., 0.);
        for (c, u) in units {
            let next = cap + u;
            val += c * u;
            if !next.is_finite() || !val.is_finite() || next <= cap {
                return Err(Error::Numerical);
            }
            cap = next;
            points.push((cap, val, c));
        }
        Ok(Self { points })
    }
    pub fn costs(&self, loads: &[f64], out: &mut [f64]) -> Result<()> {
        if loads.len() != out.len() {
            return Err(Error::InvalidModel);
        }
        let limit = self.points.last().unwrap().0;
        for (&d, y) in loads.iter().zip(out) {
            if !d.is_finite() {
                return Err(Error::InvalidModel);
            }
            if d < 0. || d > limit {
                return Err(Error::Infeasible);
            }
            let j = self.points.partition_point(|p| p.0 < d);
            let (cap, base, _) = if j == 0 {
                (0., 0., 0.)
            } else {
                self.points[j - 1]
            };
            *y = base + (d - cap) * self.points[j].2;
        }
        Ok(())
    }
}
