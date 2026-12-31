use super::*;
use nalgebra::{DMatrix, DVector};

impl Model {
    /// Pivot columns of the transposed *augmented* system so that a
    /// contradictory RHS cannot be discarded just because A has low rank.
    /// Bound dense temporary storage and work for sparse models.
    pub(super) fn presolved(&self, solve: impl Fn(&Model) -> Result<Solution>) -> Result<Solution> {
        let m = self.eq.len();
        let n = self.vars.len() + 1;
        if !(2..=256).contains(&m) || m.saturating_mul(n) > 262144 {
            return solve(self);
        }
        let mut a = DMatrix::zeros(n, m);
        for (i, row) in self.eq.iter().enumerate() {
            let scale = row
                .terms
                .iter()
                .fold(row.rhs.abs(), |s, (_, v)| s.max(v.abs()));
            if scale == 0. {
                continue;
            }
            for &(j, v) in &row.terms {
                a[(j, i)] = v / scale
            }
            a[(n - 1, i)] = row.rhs / scale;
        }
        let qr = a.col_piv_qr();
        let mut order = DVector::from_iterator(m, 0..m);
        qr.p().permute_rows(&mut order);
        let r = qr.unpack_r();
        let tol = 8. * f64::EPSILON * n.max(m) as f64;
        let rank = (0..m.min(n)).take_while(|&j| r[(j, j)].abs() > tol).count();
        if rank == m {
            return solve(self);
        }
        let reduced = Model {
            eq: order
                .iter()
                .take(rank)
                .map(|&j| self.eq[j].clone())
                .collect(),
            vars: self.vars.clone(),
            le: self.le.clone(),
            soc: self.soc.clone(),
        };
        // A feasible optimum of the relaxation is optimal for the original.
        // If the numerical rank was too small, retry with all rows, including
        // when the reduced problem appeared unbounded.
        if let Ok(mut s) = solve(&reduced) {
            s.stats.removed_equalities = m - rank;
            if let Some(d) = &mut s.stats.row_prices {
                let start = self.le.len();
                let prices = d.split_off(start);
                d.resize(start + m, 0.);
                for (&i, v) in order.iter().zip(prices) {
                    d[start + i] = v
                }
            }
            if let Ok(s) = self.checked(s.x, s.stats) {
                return Ok(s);
            }
        }
        solve(self)
    }
}

/// A tall affine cone tail is B [x;1] with B=[A,-b]. Thin QR preserves
/// its norm including the constant part. Keep all R rows even at low rank.
/// The size and density guards avoid expanding large sparse matrices.
pub(super) fn compact_cone(block: &[Row], n: usize) -> Option<Vec<Row>> {
    let m = block.len() - 1;
    let p = n + 1;
    if p > 128
        || m < 2 * p
        || m.saturating_mul(p) > 1_048_576
        || block[1..].iter().map(|r| r.terms.len()).sum::<usize>() < m * n / 3
    {
        return None;
    }
    let mut b = DMatrix::zeros(m, p);
    for (i, row) in block[1..].iter().enumerate() {
        for &(j, a) in &row.terms {
            b[(i, j)] = a
        }
        b[(i, n)] = -row.rhs;
    }
    let r = b.qr().unpack_r();
    if !r.iter().all(|a| a.is_finite()) {
        return None;
    }
    let mut result = Vec::with_capacity(p + 1);
    result.push(block[0].clone());
    for i in 0..p {
        result.push(Row {
            terms: (i..n)
                .filter_map(|j| (r[(i, j)] != 0.).then_some((j, r[(i, j)])))
                .collect(),
            rhs: -r[(i, n)],
        })
    }
    Some(result)
}
