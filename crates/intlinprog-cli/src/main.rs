use intlinprog_core::{
    Model,
    risk::{Panel, rolling_book},
};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{self, BufReader, Read},
};

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "expected MODE [model.json], cvar FILE TAIL CAP or rolling FILE WINDOW TAIL";
    let mode = args.first().ok_or(usage)?;
    let result = if matches!(mode.as_str(), "rolling" | "cvar") {
        if args.len() != 4 {
            return Err(usage.into());
        }
        let p = Panel::open(&args[1])?;
        let a = args[2].parse().map_err(|_| "expected positive integer")?;
        if mode == "rolling" {
            let k = args[3].parse().map_err(|_| "expected tail count")?;
            if a == 0 || a > p.dates.len() {
                return Err("invalid window".into());
            }
            let width = p.dates.len() - a + 1;
            let mut buf = vec![0; p.names.len() * width];
            let threads = std::thread::available_parallelism().map_or(1, usize::from);
            rolling_book(&p.basis_points()?, a, k, threads, &mut buf)
                .map_err(|e| format!("{e:?}"))?;
            let losses: Vec<_> = buf.chunks(width).collect();
            json!({"assets":p.names,"omitted":p.omitted,"end_dates":p.dates[a-1..],"tail":k,"loss_sums_bp":losses})
        } else {
            let cap = args[3].parse().map_err(|_| "expected cap")?;
            let s = p
                .cvar(a, cap)
                .and_then(|m| m.interior())
                .map_err(|e| format!("{e:?}"))?;
            json!({"assets":p.names,"observations":p.dates.len(),"omitted":p.omitted,"weights":s.x[..p.names.len()],"expected_shortfall":s.objective,"threshold":s.x[p.names.len()],"stats":s.stats})
        }
    } else {
        if args.len() > 2 {
            return Err(usage.into());
        }
        let input: Box<dyn Read> = match args.get(1) {
            Some(path) => Box::new(BufReader::new(File::open(path).map_err(|e| e.to_string())?)),
            None => Box::new(io::stdin().lock()),
        };
        let m: Model = serde_json::from_reader(input).map_err(|e| e.to_string())?;
        let s = match mode.as_str() {
            "linprog" => m.linprog(),
            "simplex" => m.simplex(),
            "interior" => m.interior(),
            "intlinprog" => m.intlinprog(100_000),
            "coneprog" => m.coneprog(),
            _ => return Err(usage.into()),
        }
        .map_err(|e| format!("{e:?}"))?;
        json!(s)
    };
    println!("{result}");
    Ok(())
}
