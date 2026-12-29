//! Compile with rustc --edition 2021. Run at repo root after restoring CSVs.
use std::{fmt::Write, fs};
const D: &str = "results/beam/scale";
fn rows(file: &str) -> Vec<Vec<String>> {
    fs::read_to_string(file)
        .unwrap_or_else(|e| panic!("{file} {e}"))
        .lines()
        .skip(1)
        .map(|r| r.split(',').map(str::to_owned).collect())
        .collect()
}
fn num(s: &str) -> usize {
    s.parse().unwrap()
}
fn optimal(r: &[String]) -> bool {
    r[2] == r[3]
}
fn pairs(a: &[Vec<String>], b: &[Vec<String>]) -> (usize, usize) {
    assert_eq!(a.len(), b.len());
    let (mut plus, mut minus) = (0, 0);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(&x[..3], &y[..3]);
        plus += usize::from(optimal(x) && !optimal(y));
        minus += usize::from(!optimal(x) && optimal(y));
    }
    (plus, minus)
}
fn main() {
    let mut acc=String::from("study,side,epoch,unique_scored,model,train_s_cumulative,train_top1,train_ce,validation_n,optimal,solved\n");
    let mut beam=String::from("study,side,model,width,max_steps,test_n,optimal,solved,excess_moves,parents,total_s,ms_per_puzzle,us_per_parent,opt_depth4,opt_depth5,opt_depth6,opt_depth7\n");
    let mut matched =
        String::from("study,side,width,arm_A,arm_B,n,A_only_optimal,B_only_optimal,net\n");
    let mut pic = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="828" viewBox="0 0 1200 828">
 <rect width="1200" height="828" fill="#f5f7fb"/><style>text{font:16px 'Segoe UI',Arial,sans-serif;fill:#20304a}.title{font-size:28px;font-weight:700}.bold{font-size:19px;font-weight:600}.small{font-size:14px;fill:#556477}</style>
 <text x="36" y="46" class="title">Доля кратчайших решений по эпохам</text>
 <text x="36" y="79">По 320 контрольных стартов • глубины 4–7 • ширина 8 • до 128 уровней</text>
 <path d="M855 43h30" stroke="#036d75" stroke-width="4"/><text x="895" y="49">SNN</text>
 <path d="M965 43h30" stroke="#bf4c1f" stroke-width="4"/><text x="1004" y="49">Трансформер</text>"##,
    );
    for (idx, (id, epochs, per)) in [
        ("fresh", vec![1, 2, 4, 6, 8, 10, 12, 16, 20, 24], 16384),
        ("fixed", vec![1, 4, 8, 12, 16, 24, 32, 40, 48], 4096),
    ]
    .into_iter()
    .enumerate()
    {
        for side in [3, 4] {
            let p = format!("{D}/{id}{side}/out");
            let name = if idx == 0 {
                "16 384 позиции за эпоху"
            } else {
                "4 096 позиций за эпоху"
            };
            let last = *epochs.last().unwrap();
            let x = 32 + 578 * (side - 3);
            let y = 110 + 330 * idx;
            writeln!(pic,r##"<g transform="translate({x} {y})"><rect width="558" height="308" fill="white" rx="14"/><text x="20" y="33" class="bold">{side}×{side}×{side}   ·   {name}</text>"##).unwrap();
            for t in 0..=4 {
                let gy = 254 - 49 * t;
                let a = 25 * t;
                writeln!(pic,r##"<path d="M68 {gy}h448" stroke="#e4e9f0"/><text x="57" y="{}" text-anchor="end" class="small">{a}%</text>"##,gy+5).unwrap();
            }
            let sx = |e: usize| 68. + 448. * e as f64 / last as f64;
            for i in 0..=6 {
                let e = i * last / 6;
                writeln!(
                    pic,
                    r#"<text x="{}" y="281" text-anchor="middle" class="small">{e}</text>"#,
                    sx(e)
                )
                .unwrap();
            }
            for (model, color) in [("trans", "#bf4c1f"), ("joint", "#036d75")] {
                let tr = rows(&format!("{p}/{model}/epochs.csv"));
                let mut line = String::new();
                for &e in &epochs {
                    let r = &rows(&format!("{p}/sweep/{model}_v{e}_w8_summary.csv"))[0];
                    let cum: f64 = tr[..e]
                        .iter()
                        .map(|row| row[2].parse::<f64>().unwrap())
                        .sum();
                    writeln!(
                        acc,
                        "{id},{side},{e},{},{model},{cum:.4},{},{},{},{},{}",
                        e * per,
                        tr[e - 1][5],
                        tr[e - 1][3],
                        r[1],
                        r[2],
                        r[3]
                    )
                    .unwrap();
                    let gx = sx(e);
                    let gy = 254. - 196. * num(&r[2]) as f64 / num(&r[1]) as f64;
                    write!(line, "{gx:.2},{gy:.2} ").unwrap();
                    writeln!(pic,r#"<circle cx="{gx}" cy="{gy}" r="4.1" fill="{color}"><title>{model} · эпоха {e} · {}/{}</title></circle>"#,r[2],r[1]).unwrap();
                }
                writeln!(pic,r#"<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round"/>"#).unwrap();
            }
            pic.push_str("</g>");
            for w in [8, 32, 128, 256] {
                if idx == 1 && w != 8 {
                    continue;
                }
                let read = |m: &str| rows(&format!("{p}/sweep/{m}_w{w}_test.csv"));
                let joint = read("joint");
                for model in ["trans", "joint", "reset", "silent"] {
                    if (w != 8 && ["reset", "silent"].contains(&model))
                        || (idx == 1 && model == "silent")
                    {
                        continue;
                    }
                    let r = &rows(&format!("{p}/sweep/{model}_w{w}_summary.csv"))[0];
                    let f = read(model);
                    let mut ds = [0; 4];
                    for row in &f {
                        if optimal(row) {
                            ds[num(&row[2]) - 4] += 1;
                        }
                    }
                    writeln!(
                        beam,
                        "{id},{side},{model},{w},128,{},{},{},{},{}",
                        r[1..].join(","),
                        ds[0],
                        ds[1],
                        ds[2],
                        ds[3]
                    )
                    .unwrap();
                    if model != "joint" {
                        let (a, b) = pairs(&joint, &f);
                        writeln!(
                            matched,
                            "{id},{side},{w},joint,{model},{},{a},{b},{}",
                            f.len(),
                            a as i32 - b as i32
                        )
                        .unwrap();
                    }
                }
            }
        }
    }
    pic.push_str(r#"<text x="35" y="803" class="small">Верхний ряд — новые участки траекторий. Нижний — отдельное обучение, длины блужданий 4–11 в равных долях. Один seed.</text></svg>"#);
    for (name, v) in [
        ("epochs.csv", acc),
        ("search.csv", beam),
        ("paired.csv", matched),
        ("epochs.svg", pic),
    ] {
        fs::write(format!("{D}/{name}"), v).unwrap();
    }
}
