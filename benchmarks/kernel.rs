use intlinprog_core::{
    Model,
    risk::{Panel, rolling_book},
};
use std::{fs, hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args[1] != "rolling" {
        let m: Model = serde_json::from_slice(&fs::read(&args[2]).unwrap()).unwrap();
        for i in 0..10 {
            let model = black_box(&m);
            let start = Instant::now();
            let s = match args[1].as_str() {
                "simplex" => model.simplex(),
                "interior" | "coneprog" => model.coneprog_with_tolerance(1e-11),
                "intlinprog" => model.intlinprog(100000),

                _ => unreachable!(),
            }
            .unwrap();
            let ns = start.elapsed().as_nanos();
            if i > 0 {
                println!("{ns} {:.17e}", s.objective)
            }
            if i == 9 {
                fs::write(&args[3], serde_json::to_vec(&s).unwrap()).unwrap()
            }
        }
        return;
    }
    let series = Panel::open(&args[2]).unwrap().basis_points().unwrap();
    let window = args[4].parse::<usize>().unwrap();
    let k = args[5].parse::<usize>().unwrap();
    let threads = args[6].parse::<usize>().unwrap();
    let width = series[0].len() - window + 1;

    let mut out = vec![0; series.len() * width];
    for i in 0..10 {
        let start = Instant::now();
        rolling_book(black_box(&series), window, k, threads, black_box(&mut out)).unwrap();
        let ns = start.elapsed().as_nanos();
        let checksum: i64 = out
            .iter()
            .enumerate()
            .map(|(i, x)| x * (i % 13 + 1) as i64)
            .sum();
        if i > 0 {
            println!("{ns} {checksum}")
        }
    }
    fs::write(
        &args[3],
        out.iter()
            .flat_map(|x| (*x as i32).to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
}
