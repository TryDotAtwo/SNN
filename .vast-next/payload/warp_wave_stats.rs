pub fn number_list(value: &str) -> Result<Vec<i32>, String> {
    let parse = |v: &str| v.parse::<i32>().map_err(|_| format!("invalid number {v}"));
    let mut out = vec![];
    for entry in value.split(',') {
        let (lo, hi) = entry.split_once("..").unwrap_or((entry, entry));
        let (lo, hi) = (parse(lo)?, parse(hi)?);
        if lo < 0 || hi < lo || i64::from(hi) - i64::from(lo) > 1024 {
            return Err(format!("invalid range {entry}"));
        }
        for n in lo..=hi {
            if !out.contains(&n) {
                out.push(n);
            }
        }
    }
    Ok(out)
}

pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let index = (sorted.len() - 1) as f64 * q;
    let (a, b) = (
        sorted[index.floor() as usize],
        sorted[index.ceil() as usize],
    );
    a + index.fract() * (b - a)
}
