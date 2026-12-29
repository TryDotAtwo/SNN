//! Pair every result by the entire start state. Publish solved flags
//! separately from exact distances and scramble witness lengths.
use std::{fmt::Write, fs};
const D: &str = "results/beam/scale";
fn rows(f: &str) -> Vec<Vec<String>> {
    fs::read_to_string(f)
        .unwrap_or_else(|e| panic!("{f} {e}"))
        .lines()
        .skip(1)
        .map(|r| r.split(',').map(str::to_owned).collect())
        .collect()
}
fn flag(s: &str) -> usize {
    usize::from(!s.is_empty())
}
fn main() {
    let mut summary=String::from("series,side,kind,length,width,n,snn_solved,transformer_solved,both,snn_only,transformer_only,neither,snn_mean_ms,transformer_mean_ms\n");
    let mut flags = String::from("series,side,kind,length,start_id,state,scramble");
    let mut raw=String::from("series,side,kind,length,start_id,state,scramble,width,snn_solved,transformer_solved,snn_length,transformer_length,snn_ms,transformer_ms,snn_actions,transformer_actions\n");
    for w in [8, 32, 128, 256] {
        write!(flags, ",snn_w{w},transformer_w{w}").unwrap();
    }
    flags.push('\n');
    for size in [3, 4] {
        for (series, long) in [("fresh", false), ("fresh", true), ("fixed", false)] {
            let kind = if long { "scramble" } else { "exact" };
            let dir = format!("{D}/{series}{size}/out");
            let tag = if long { "long" } else { "sweep" };
            let suffix = if long { "_long" } else { "" };
            let mut arms = Vec::new();
            let mut ws = vec![8, 32, 128, 256];
            if series == "fixed" {
                ws.truncate(1);
            }
            for &w in &ws {
                for m in ["joint", "trans"] {
                    arms.push(rows(&format!("{dir}/{tag}/{m}{suffix}_w{w}_test.csv")));
                }
            }
            let scrambles = if long {
                rows(&format!(
                    "{dir}/hard{}.csv",
                    if size == 3 { 18 } else { 36 }
                ))
            } else {
                vec![]
            };
            for (i, r) in arms[0].iter().enumerate() {
                let path = if long {
                    assert_eq!(scrambles[i][2], r[1]);
                    &scrambles[i][3][..]
                } else {
                    ""
                };
                let key = format!("{series},{size},{kind},{},{},{},{path}", r[2], r[0], r[1]);
                flags += &key;
                for (h, &w) in ws.iter().enumerate() {
                    let a = &arms[2 * h][i];
                    let b = &arms[2 * h + 1][i];
                    assert_eq!(&a[..3], &r[..3]);
                    assert_eq!(&b[..3], &r[..3]);
                    let (x, y) = (flag(&a[3]), flag(&b[3]));
                    write!(flags, ",{x},{y}").unwrap();
                    writeln!(
                        raw,
                        "{key},{w},{x},{y},{},{},{},{},{},{}",
                        a[3], b[3], a[5], b[5], a[6], b[6]
                    )
                    .unwrap();
                }
                if series == "fixed" {
                    flags.push_str(",,,,,,");
                }
                flags.push('\n');
            }
            for l in if long { [10, 15, 25, 50] } else { [4, 5, 6, 7] } {
                for (h, &w) in ws.iter().enumerate() {
                    let (mut a, mut b, mut both, mut n, mut t, mut u) = (0, 0, 0, 0, 0., 0.);
                    for (x, y) in arms[2 * h].iter().zip(&arms[2 * h + 1]) {
                        if x[2] != l.to_string() {
                            continue;
                        }
                        a += flag(&x[3]);
                        b += flag(&y[3]);
                        both += flag(&x[3]) * flag(&y[3]);
                        t += x[5].parse::<f64>().unwrap();
                        u += y[5].parse::<f64>().unwrap();
                        n += 1;
                    }
                    writeln!(
                        summary,
                        "{series},{size},{kind},{l},{w},{n},{a},{b},{both},{},{},{},{:.4},{:.4}",
                        a - both,
                        b - both,
                        n + both - a - b,
                        t / n as f64,
                        u / n as f64
                    )
                    .unwrap();
                }
            }
        }
    }
    for (file, data) in [
        ("starts.csv", flags),
        ("paths.csv", raw),
        ("success.csv", summary),
    ] {
        fs::write(format!("{D}/{file}"), data).unwrap();
    }
}
