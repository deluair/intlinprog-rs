use intlinprog_core::Dispatch;
use std::{hint::black_box, time::Instant};
fn main() {
    if let Some(mode) = std::env::args().nth(1) {
        return covering(mode == "simplex");
    }

    let dispatch = Dispatch::new(
        (0..256)
            .map(|j| ((j + 1) as f64, (1 + j % 7) as f64))
            .collect(),
    )
    .unwrap();
    let loads: Vec<_> = (0..262144).map(|i| ((i * 37usize) % 1019) as f64).collect();
    let mut out = vec![0.; loads.len()];
    for i in 0..10 {
        let start = Instant::now();
        dispatch
            .costs(black_box(&loads), black_box(&mut out))
            .unwrap();
        let ns = start.elapsed().as_nanos();
        let checksum = out
            .iter()
            .enumerate()
            .map(|(i, y)| (i % 13 + 1) as f64 * y)
            .sum::<f64>();
        if i != 0 {
            println!("{ns} {checksum:.17}");
        }
    }
}

fn covering(simplex: bool) {
    use intlinprog_core::{Model, Row, Var};
    let model = Model {
        vars: (0..1025)
            .map(|j| Var {
                lower: Some(0.),
                upper: None,
                cost: (1 + j * 17 % 31) as f64,
                integer: false,
            })
            .collect(),
        le: (0..1024)
            .map(|j| Row {
                terms: vec![(j, -1.), (j + 1, -1.)],
                rhs: -((1 + j * 19 % 37) as f64),
            })
            .collect(),
        eq: vec![],
        soc: vec![],
    };
    for i in 0..10 {
        let start = Instant::now();
        let model = black_box(&model);
        let sol = if simplex {
            model.simplex()
        } else {
            model.linprog()
        }
        .unwrap();
        let ns = start.elapsed().as_nanos();
        if i > 0 {
            println!("{ns} {:.17}", sol.objective);
        }
    }
}
