//! Historical loss optimization. Input is a wide, dated panel of decimal returns.
use super::{Error, Model, Row, Var};
use flate2::read::MultiGzDecoder;
use std::{fs::File, io::Read, path::Path};

pub struct Panel {
    pub names: Vec<String>,
    pub dates: Vec<String>,
    pub omitted: usize,
    // One contiguous time series per asset.
    series: Vec<Vec<f64>>,
}
impl Panel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| e.to_string())?;
        if path.extension().is_some_and(|e| e == "gz") {
            Self::read(MultiGzDecoder::new(file))
        } else {
            Self::read(file)
        }
    }
    pub fn read(reader: impl Read) -> Result<Self, String> {
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(reader);
        let h = csv.headers().map_err(|e| e.to_string())?;
        if h.len() < 2
            || h.get(0) != Some("date")
            || h.iter().any(str::is_empty)
            || h.iter().collect::<std::collections::HashSet<_>>().len() != h.len()
        {
            return Err("expected date and unique named return columns".into());
        }
        let mut panel = Self {
            names: h.iter().skip(1).map(String::from).collect(),
            dates: vec![],
            omitted: 0,
            series: vec![vec![]; h.len() - 1],
        };
        let mut previous = String::new();
        let mut buf = Vec::with_capacity(h.len());
        for (i, record) in csv.records().enumerate() {
            let r = record.map_err(|e| e.to_string())?;
            if &r[0] <= previous.as_str() {
                return Err(format!("row {}: expected increasing date", i + 2));
            }
            previous.clear();
            previous.push_str(&r[0]);
            buf.clear();
            for (j, s) in r.iter().skip(1).enumerate() {
                if s.is_empty()
                    || s == "."
                    || ["na", "nan", "null", "n/a"]
                        .iter()
                        .any(|x| s.eq_ignore_ascii_case(x))
                {
                    continue;
                }
                let x = s
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| {
                        format!("row {}, invalid return in {}", i + 2, panel.names[j])
                    })?;
                buf.push(x);
            }
            if buf.len() != panel.names.len() {
                panel.omitted += 1;
                continue;
            }
            panel.dates.push(previous.clone());
            for (col, &x) in panel.series.iter_mut().zip(&buf) {
                col.push(x)
            }
        }
        if panel.dates.is_empty() {
            return Err("no complete observations".into());
        }
        Ok(panel)
    }
    /// Require exact ticks for histogram optimization. Never silently quantize.
    pub fn basis_points(&self) -> Result<Vec<Vec<i16>>, String> {
        self.series
            .iter()
            .map(|s| {
                s.iter()
                    .map(|x| {
                        let b = x * 1e4;
                        if (b - b.round()).abs() > 1e-9
                            || !(i16::MIN as f64..=i16::MAX as f64).contains(&b.round())
                        {
                            return Err(format!("return {x} outside i16 basis point grid"));
                        }
                        Ok(b.round() as i16)
                    })
                    .collect()
            })
            .collect()
    }
    /// Minimize historical expected shortfall with long-only weights and a cap.
    /// x = [weights, threshold, excess losses]. Costs and losses in decimal units.
    pub fn cvar(&self, tail: usize, cap: f64) -> Result<Model, Error> {
        let n = self.series.len();
        let m = self.series[0].len();
        if tail == 0 || tail > m || !cap.is_finite() || cap <= 0. || cap > 1. {
            return Err(Error::InvalidModel);
        }
        let mut vars = vec![
            Var {
                cost: 0.,
                lower: Some(0.),
                upper: Some(cap),
                integer: false
            };
            n
        ];
        vars.push(Var {
            cost: 1.,
            lower: None,
            upper: None,
            integer: false,
        });
        vars.extend(vec![
            Var {
                cost: 1. / tail as f64,
                lower: Some(0.),
                upper: None,
                integer: false
            };
            m
        ]);
        let eq = vec![Row {
            terms: (0..n).map(|j| (j, 1.)).collect(),
            rhs: 1.,
        }];
        let le = (0..m)
            .map(|t| {
                let mut terms: Vec<_> = self
                    .series
                    .iter()
                    .enumerate()
                    .filter_map(|(j, s)| (s[t] != 0.).then_some((j, -s[t])))
                    .collect();
                terms.extend([(n, -1.), (n + 1 + t, -1.)]);
                Row { terms, rhs: 0. }
            })
            .collect();
        Ok(Model {
            vars,
            eq,
            le,
            soc: vec![],
        })
    }
}

/// Solve each rolling LP min sum(r_i z_i), 0<=z<=1, sum z=k.
/// Returns negated optimal values (divide by k for expected shortfall in bp).
/// One histogram reused across windows. Ties at the threshold fill remaining mass.
pub fn rolling_loss(r: &[i16], window: usize, k: usize, out: &mut [i64]) -> Result<(), Error> {
    rolling_book(&[r], window, k, 1, out)
}

/// Process equal-length, asset-major series in contiguous worker blocks.
/// Output is laid out by asset then increasing window end date.
pub fn rolling_book<T: AsRef<[i16]> + Sync>(
    series: &[T],
    window: usize,
    k: usize,
    threads: usize,
    out: &mut [i64],
) -> Result<(), Error> {
    let n = series.first().ok_or(Error::InvalidModel)?.as_ref().len();
    if threads == 0
        || k == 0
        || k > window
        || window > n
        || window > u32::MAX as usize
        || series.iter().any(|r| r.as_ref().len() != n)
    {
        return Err(Error::InvalidModel);
    }
    let width = n - window + 1;
    if series.len().checked_mul(width) != Some(out.len()) {
        return Err(Error::InvalidModel);
    }
    let worker = |src: &[T], dst: &mut [i64]| {
        let mut hist = vec![0u32; 65536];
        for (r, y) in src.iter().zip(dst.chunks_mut(width)) {
            sweep(r.as_ref(), window, k as i64, y, &mut hist)
        }
    };
    let chunk = series.len().div_ceil(threads);
    if chunk == series.len() {
        worker(series, out)
    } else {
        std::thread::scope(|scope| {
            let mut blocks = series.chunks(chunk).zip(out.chunks_mut(width * chunk));
            let (last, dst) = blocks.next_back().unwrap();
            for (src, dest) in blocks {
                scope.spawn(move || worker(src, dest));
            }
            worker(last, dst);
        });
    }
    Ok(())
}

fn sweep(r: &[i16], window: usize, k: i64, out: &mut [i64], hist: &mut [u32]) {
    let index = |x: i16| (x as u16 ^ 0x8000) as usize;
    for &x in &r[..window] {
        hist[index(x)] += 1
    }
    let mut cut = index(*r[..window].iter().min().unwrap());
    let mut count = 0i64;
    let mut sum = 0i64;
    // count and sum include only ticks strictly below the threshold.
    let mut balance = |a: usize, b: usize, hist: &[u32]| {
        if a < cut {
            count -= 1;
            sum -= a as i64
        }
        if b < cut {
            count += 1;
            sum += b as i64
        }
        // A gap between adjacent occupied ticks is also an optimal
        // threshold if exactly k observations are below it. Defer the
        // backwards search in this case.
        while count > k {
            cut -= 1;
            let n = hist[cut] as i64;
            count -= n;
            sum -= n * cut as i64;
        }
        while count + (hist[cut] as i64) < k {
            let n = hist[cut] as i64;
            count += n;
            sum += n * cut as i64;
            cut += 1;
        }
        (cut, k * 32768 - sum - (k - count) * cut as i64)
    };
    let (mut threshold, mut loss) = balance(65536, 65536, hist);
    out[0] = loss;
    for ((&old, &new), y) in r.iter().zip(&r[window..]).zip(&mut out[1..]) {
        let a = index(old);
        let b = index(new);
        hist[a] -= 1;
        hist[b] += 1;
        if a.min(b) <= threshold {
            (threshold, loss) = balance(a, b, hist);
        }
        *y = loss;
    }
    // Clear only bins touched by the final window for the next series.
    for &x in &r[r.len() - window..] {
        hist[index(x)] = 0
    }
}
