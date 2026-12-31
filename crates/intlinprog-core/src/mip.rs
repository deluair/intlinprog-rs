use super::*;
use std::collections::{BTreeMap, BTreeSet};
type Basis = microlp::Solution;

fn extend(s: &Basis, vs: &[Variable], r: &Row) -> Result<Option<Basis>> {
    match s
        .clone()
        .add_constraint(r.terms.iter().map(|&(i, a)| (vs[i], a)), Le, r.rhs)
    {
        Ok((o, _)) => optimal(o).map(Some),
        Err(microlp::Error::Infeasible) => Ok(None),
        Err(e) => Err(lp_error(e)),
    }
}
fn values(s: &Basis, vs: &[Variable]) -> Vec<f64> {
    vs.iter().map(|&v| s.var_value(v)).collect()
}

impl Model {
    // Conflict graph from packing inequalities with nonnegative residual activity.
    fn cliques(&self) -> Vec<Row> {
        let mut graph = BTreeMap::<usize, BTreeSet<usize>>::new();
        for r in &self.le {
            if r.terms.len() > 512
                || r.terms
                    .iter()
                    .any(|&(j, a)| a < 0. || !self.vars[j].lower.is_some_and(|l| l >= 0.))
            {
                continue;
            }
            for (k, &(i, a)) in r.terms.iter().enumerate() {
                let binary = |v: &Var| v.integer && v.lower == Some(0.) && v.upper == Some(1.);
                if !binary(&self.vars[i]) {
                    continue;
                }
                for &(j, b) in &r.terms[k + 1..] {
                    if binary(&self.vars[j]) && a + b > r.rhs {
                        graph.entry(i).or_default().insert(j);
                        graph.entry(j).or_default().insert(i);
                    }
                }
            }
        }
        let mut sets = BTreeSet::new();
        for (&i, neighbors) in &graph {
            let mut c = vec![i];
            for &j in neighbors {
                if c.iter().all(|k| graph[k].contains(&j)) {
                    c.push(j);
                }
            }
            c.sort_unstable();
            if c.len() >= 3 {
                sets.insert(c);
            }
        }
        sets.into_iter()
            .map(|c| Row {
                terms: c.into_iter().map(|j| (j, 1.)).collect(),
                rhs: 1.,
            })
            .collect()
    }

    // Scale MIR by d - (b mod d) to keep coefficients integral.
    fn rounding(&self, x: &[f64]) -> Vec<(Row, bool)> {
        let mut out = vec![];
        for r in &self.le {
            let exact = |a: f64| a.fract() == 0. && a.abs() <= 1e9;
            if !exact(r.rhs)
                || r.terms
                    .iter()
                    .any(|&(j, a)| !exact(a) || !self.vars[j].lower.is_some_and(|l| l >= 0.))
            {
                continue;
            }
            let pure = r.terms.iter().all(|&(j, _)| self.vars[j].integer);
            let mut best = 1e-7;
            let mut cut = None;
            for d in r
                .terms
                .iter()
                .map(|&(_, a)| a.abs() as i64)
                .filter(|&d| d > 1)
                .take(32)
            {
                let b = r.rhs as i64;
                let f = b.rem_euclid(d);
                if f == 0 {
                    continue;
                }
                let scale = if pure { 1 } else { d - f };
                let terms = r
                    .terms
                    .iter()
                    .filter_map(|&(j, a)| {
                        let a = a as i64;
                        let k = if !self.vars[j].integer {
                            a.min(0)
                        } else if pure {
                            a.div_euclid(d)
                        } else {
                            scale * a.div_euclid(d) + (a.rem_euclid(d) - f).max(0)
                        };
                        (k != 0).then_some((j, k as f64))
                    })
                    .collect();
                let row = Row {
                    terms,
                    rhs: (scale * b.div_euclid(d)) as f64,
                };
                let violation = (row.activity(x) - row.rhs) / scale as f64;
                if violation > best {
                    best = violation;
                    cut = Some(row);
                }
            }
            if let Some(c) = cut {
                out.push((c, pure));
            }
            if out.len() == 64 {
                break;
            }
        }
        out
    }

    fn pump(&self, mut x: Vec<f64>, ints: &[usize], stats: &mut Stats) -> Result<Option<Solution>> {
        let mut seen = BTreeSet::new();
        for step in 0..12 {
            stats.pump_steps += 1;
            let mut target: Vec<_> = ints
                .iter()
                .map(|&i| {
                    x[i].round()
                        .clamp(self.vars[i].lower.unwrap(), self.vars[i].upper.unwrap())
                })
                .collect();
            if !seen.insert(target.iter().map(|v| *v as i64).collect::<Vec<_>>()) {
                let k = step % ints.len();
                let i = ints[k];
                let v = &self.vars[i];
                let t = target[k];
                target[k] = if t < v.upper.unwrap() && (t <= x[i] || t == v.lower.unwrap()) {
                    t + 1.
                } else {
                    (t - 1.).max(v.lower.unwrap())
                };
            }
            let mut fixed = self.clone();
            for (&i, &t) in ints.iter().zip(&target) {
                fixed.vars[i].lower = Some(t);
                fixed.vars[i].upper = Some(t);
            }
            let (p, vs) = fixed.problem();
            match p.solve() {
                Ok(o) => {
                    let mut z = values(&optimal(o)?, &vs);
                    for (&i, &t) in ints.iter().zip(&target) {
                        z[i] = t;
                    }
                    return self.checked(z, Stats::default()).map(Some);
                }
                Err(microlp::Error::Infeasible) => (),
                Err(e) => return Err(lp_error(e)),
            }
            let mut projection = self.clone();
            for v in &mut projection.vars {
                v.cost = 0.;
            }
            let (mut p, vs) = projection.problem();
            for (&i, &t) in ints.iter().zip(&target) {
                let delta = p.add_var(1., (0., f64::INFINITY));
                for sign in [-1., 1.] {
                    p.add_constraint([(vs[i], sign), (delta, -1.)], Le, sign * t);
                }
            }
            x = values(&optimal(p.solve().map_err(lp_error)?)?, &vs);
        }
        Ok(None)
    }

    pub fn intlinprog(&self, node_limit: usize) -> Result<Solution> {
        self.validate(true, false)?;
        let mut model = self.clone();
        let mut ints = vec![];
        for (j, v) in model.vars.iter_mut().enumerate() {
            if v.integer {
                ints.push(j);
                v.lower = v.lower.map(f64::ceil);
                v.upper = v.upper.map(f64::floor);
                if v.lower > v.upper {
                    return Err(Error::Infeasible);
                }
            }
        }
        if ints.is_empty() {
            return self.linprog();
        }
        let (p, vs) = model.problem();
        let mut root = optimal(p.solve().map_err(|e| match e {
            microlp::Error::Unbounded => Error::UnboundedRelaxation,
            _ => lp_error(e),
        })?)?;
        let mut stats = Stats::default();
        let mut incumbent = None;
        let cliques = model.cliques();
        for round in 0..4 {
            let x = values(&root, &vs);
            if ints.iter().all(|&j| (x[j] - x[j].round()).abs() < 1e-7) {
                break;
            }
            if round == 0 {
                incumbent = model.pump(x.clone(), &ints, &mut stats)?;
            }
            let mut changed = false;
            let cuts = cliques
                .iter()
                .filter(|r| r.activity(&x) > 1. + 1e-7)
                .map(|r| (r.clone(), 0))
                .chain(
                    model
                        .rounding(&x)
                        .into_iter()
                        .map(|(r, pure)| (r, if pure { 1 } else { 2 })),
                );
            for (r, kind) in cuts.take(64) {
                if r.terms
                    .iter()
                    .map(|&(i, a)| a * root.var_value(vs[i]))
                    .sum::<f64>()
                    <= r.rhs + 1e-7
                {
                    continue;
                }
                root = extend(&root, &vs, &r)?.ok_or(Error::Infeasible)?;
                match kind {
                    0 => stats.clique += 1,
                    1 => stats.gomory += 1,
                    _ => stats.mir += 1,
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }
        let mut stack = vec![root];
        while let Some(s) = stack.pop() {
            if stats.nodes >= node_limit {
                return Err(Error::NodeLimit);
            }
            stats.nodes += 1;
            let bound = s.objective();
            if incumbent
                .as_ref()
                .is_some_and(|z| bound >= z.objective - 1e-8)
            {
                continue;
            }
            let mut x = values(&s, &vs);
            let mut candidates: Vec<_> = ints
                .iter()
                .copied()
                .filter(|&j| (x[j] - x[j].round()).abs() > 1e-7)
                .collect();
            if candidates.is_empty() {
                for &i in &ints {
                    x[i] = x[i].round();
                }
                let z = self.checked(x, Stats::default())?;
                if (bound - z.objective).abs() > 1e-6 {
                    return Err(Error::Numerical);
                }
                if incumbent
                    .as_ref()
                    .is_none_or(|old| z.objective < old.objective)
                {
                    incumbent = Some(z);
                }
                continue;
            }
            let frac = |j: usize| (x[j] - x[j].round()).abs();
            candidates.sort_unstable_by(|&a, &b| frac(b).total_cmp(&frac(a)));
            let mut best = -1.;
            let mut children = vec![];
            for &j in candidates.iter().take(4) {
                let mut pair = Vec::with_capacity(2);
                for sign in [1., -1.] {
                    stats.probes += 1;
                    let cut = Row {
                        terms: vec![(j, sign)],
                        rhs: (sign * x[j]).floor(),
                    };
                    if let Some(child) = extend(&s, &vs, &cut)? {
                        if (sign * child.var_value(vs[j])) > cut.rhs + 1e-7 {
                            return Err(Error::Numerical);
                        }
                        pair.push(child);
                    }
                }
                pair.sort_by(|a, b| b.objective().total_cmp(&a.objective()));
                if pair.len() < 2 {
                    children = pair;
                    break;
                }
                let score = (pair[1].objective() - bound).max(0.)
                    + 0.1 * (pair[0].objective() - bound).max(0.);
                if score > best {
                    best = score;
                    children = pair;
                }
            }
            stack.extend(children);
        }
        let mut z = incumbent.ok_or(Error::Infeasible)?;
        z.stats = stats;
        Ok(z)
    }
}
