use intlinprog_core::{
    Dispatch, Error, Model, Row, Var,
    risk::{Panel, rolling_book, rolling_loss},
};

fn var(cost: f64) -> Var {
    Var {
        cost,
        lower: None,
        upper: None,
        integer: false,
    }
}
fn row(a: &[f64], rhs: f64) -> Row {
    Row {
        terms: a
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v != 0.)
            .collect(),
        rhs,
    }
}
fn model(vars: Vec<Var>) -> Model {
    Model {
        vars,
        le: vec![],
        eq: vec![],
        soc: vec![],
    }
}

#[test]
fn dependent_and_contradictory_rows() {
    let mut m = model(vec![var(1.), var(2.)]);
    m.eq = vec![
        row(&[], 0.),
        row(&[1., 1.], 3.),
        row(&[1., -1.], 1.),
        row(&[4., 0.], 8.),
        row(&[0., -2.], -2.),
    ];
    m.le = vec![row(&[1.], 9.)];
    for s in [m.simplex().unwrap(), m.interior().unwrap()] {
        assert!((s.objective - 4.).abs() < 1e-7);
        assert_eq!(s.stats.removed_equalities, 3);
        assert!(s.stats.max_violation < 1e-7);
    }
    let prices = m.simplex().unwrap().stats.row_prices.unwrap();
    assert_eq!(prices.len(), 6);
    for j in 0..2 {
        let price: f64 =
            m.eq.iter()
                .zip(&prices[1..])
                .map(|(r, p)| {
                    p * r
                        .terms
                        .iter()
                        .filter(|(i, _)| *i == j)
                        .map(|(_, v)| v)
                        .sum::<f64>()
                })
                .sum();
        assert!((price - m.vars[j].cost).abs() < 1e-7);
    }
    m.eq[4].rhs = -3.;
    assert_eq!(m.linprog().unwrap_err(), Error::Infeasible);
    assert_eq!(m.interior().unwrap_err(), Error::Infeasible);
}

#[test]
fn affine_cone_with_dependent_columns() {
    let mut m = model(vec![var(1.), var(0.)]);
    let mut cone = vec![row(&[-1.], 0.)];
    for i in 0..12 {
        cone.push(row(&[0., 1.], if i % 2 == 0 { 1. } else { 3. }))
    }
    m.soc.push(cone);
    let s = m.coneprog_with_tolerance(1e-10).unwrap();
    assert!((s.x[1] - 2.).abs() < 1e-6);
    assert!((s.objective - 12f64.sqrt()).abs() < 1e-8);
    assert_eq!(s.stats.removed_cone_rows, 9);
    assert!(s.stats.absolute_gap.unwrap() < 1e-8);
    assert_eq!(
        m.coneprog_with_tolerance(f64::NAN).unwrap_err(),
        Error::InvalidModel
    );
}

#[test]
fn cover_and_mip_start() {
    let mut m = model(vec![
        Var {
            integer: true,
            lower: Some(-0.1),
            upper: Some(1.8),
            cost: -1.
        };
        2
    ]);
    m.le.push(row(&[3., 4.], 6.));
    let s = m.mip_start(10, Some(&[0., 1.])).unwrap();
    assert_eq!(s.objective, -1.);
    assert_eq!(s.stats.cover, 1);
    assert_eq!(s.stats.pump_steps, 0);
    assert!(s.stats.root_bound.unwrap() < s.stats.cut_bound.unwrap());
    assert_eq!(
        m.mip_start(10, Some(&[1., 1.])).unwrap_err(),
        Error::InvalidModel
    );
    assert_eq!(m.mip_start(10, Some(&[])).unwrap_err(), Error::InvalidModel);
    assert_eq!(m.intlinprog(0).unwrap_err(), Error::NodeLimit);
    m.vars[0].lower = Some(0.1);
    m.vars[0].upper = Some(0.9);
    assert_eq!(m.intlinprog(10).unwrap_err(), Error::Infeasible);
}

#[test]
fn panel_validity_and_loss() {
    let p =
        Panel::read(&b"date,\"a,a\",b\n01,0.01,-0.01\n02,NA,0\n03,-.01,.01\n04,0,NaN\n05,,0\n"[..])
            .unwrap();
    assert_eq!(p.omitted, 3);
    assert_eq!(p.dates, ["01", "03"]);
    let s = p.cvar(1, 1.).unwrap().simplex().unwrap();
    assert!(s.objective.abs() < 1e-12 && (s.x[0] - 0.5).abs() < 1e-10);
    assert_eq!(
        p.cvar(2, 0.3).unwrap().interior().unwrap_err(),
        Error::Infeasible
    );
    for bad in [
        "date,a,a\n1,1,2",
        "date,a\n2,1\n1,1",
        "date,a\n1,inf",
        "date,a\n1,foo",
        "date,a\n1,null",
        "date,a\n1,1,2",
    ] {
        assert!(Panel::read(bad.as_bytes()).is_err());
    }
    assert!(
        Panel::read("date,a\n1,.00001".as_bytes())
            .unwrap()
            .basis_points()
            .is_err()
    );
}

#[test]
fn histogram_ties_extremes_and_all_tail_sizes() {
    let series = [
        [3, 3, -1, 0, 3, -2, 1, 0, 3],
        [0; 9],
        [i16::MIN, i16::MAX, -1, -1, 1, 3, 2, -5, 0],
    ];
    for w in 1..=9 {
        for k in 1..=w {
            let mut out = vec![0; 3 * (10 - w)];
            rolling_book(&series, w, k, 2, &mut out).unwrap();
            let reference: Vec<_> = series
                .iter()
                .flat_map(|x| x.windows(w))
                .map(|s| {
                    let mut v = s.to_vec();
                    v.sort_unstable();
                    -v[..k].iter().map(|x| *x as i64).sum::<i64>()
                })
                .collect();
            assert_eq!(out, reference);
        }
    }
    for (w, k) in [(1, 0), (0, 0), (2, 1), (1, 2)] {
        assert_eq!(rolling_loss(&[0], w, k, &mut [0]), Err(Error::InvalidModel))
    }
}

#[test]
fn dispatch_boundaries_and_invalid_sparse_rows() {
    let d = Dispatch::new(vec![(4., 2.), (-2., 3.)]).unwrap();
    let mut y = [0.; 3];
    d.costs(&[0., 3., 5.], &mut y).unwrap();
    assert_eq!(y, [0., -6., 2.]);
    assert_eq!(d.costs(&[5.1], &mut [0.]), Err(Error::Infeasible));
    assert_eq!(d.costs(&[f64::NAN], &mut [0.]), Err(Error::InvalidModel));
    let mut m = model(vec![var(-1.)]);
    m.le.push(Row {
        terms: vec![(0, 1.), (0, 2.)],
        rhs: 0.,
    });
    assert_eq!(m.linprog().unwrap_err(), Error::InvalidModel);
}
