//! rustc --edition 2021 training/shd/panel_report.rs -o panel_report
//! Run from the repository root, after extraction into results/events.
use std::{
    collections::HashMap,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};
type Row = HashMap<String, String>;
fn csv(path: &Path) -> Vec<Row> {
    let s = fs::read_to_string(path).unwrap();
    let mut lines = s.lines();
    let keys = lines.next().unwrap();
    lines
        .map(|line| {
            keys.split(',')
                .zip(line.split(','))
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect()
        })
        .collect()
}
fn fields(path: &Path) -> Row {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.into(), v.into()))
        .collect()
}
fn num(r: &Row, k: &str) -> f64 {
    r[k].parse().unwrap()
}
fn model_dir(base: &Path, task: &str) -> PathBuf {
    base.join("paired_4090").join(task).join("out")
}
fn main() {
    let base = Path::new("results/events");
    let tasks = [("speech", "SHD", 12), ("gesture", "DVS Gesture", 20)];
    let runs = [("native", "SNN", "#126f73"), ("fits", "FiTS", "#b64b25")];
    let mut out="gpu,task,network,neurons,params,seed,epochs,best_epoch,validation_pct,training_s,test_n,correct,accuracy_pct,p50_us,p95_us,examples_s,neuron_updates_s\n".to_string();
    for gpu in ["4090", "3070"] {
        let sources = base.join(format!("paired_{gpu}"));
        if !sources.exists() {
            continue;
        }
        for (task, title, _) in tasks {
            for (network, label, _) in runs {
                let training = model_dir(base, task);
                let here = if gpu == "4090" {
                    training.clone()
                } else {
                    sources.join(task)
                };
                let s = fields(&training.join(network).join("summary.txt"));
                let q = &csv(&here.join(format!("{network}-test/benchmark.csv")))[0];
                let pct = num(q, "accuracy") * 100.;
                let correct = (num(q, "accuracy") * num(q, "samples")).round() as usize;
                writeln!(out,"RTX {gpu},{title},{label},{},{},{},{},{},{:.4},{},{},{correct},{pct:.4},{:.3},{:.3},{},{}",
                    s["hidden"],s["parameters"],s["seed"],s["epochs"],s["best_epoch"],100.*num(&s,"best_validation_accuracy"),
                    if gpu=="4090"{s["training_seconds"].as_str()}else{""},q["samples"],num(q,"wall_ms_p50")*1000.,
                    num(q,"wall_ms_p95")*1000.,q["examples_per_second"],q["end_to_end_neuron_updates_per_second"]).unwrap();
            }
        }
    }
    fs::write(base.join("comparison.csv"), out).unwrap();
    let mut svg=r##"<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="450" viewBox="0 0 1120 450" role="img">
<title>Точность на валидации по эпохам. Сравнение полной SNN и FiTS</title>
<rect width="1120" height="450" fill="#fbfcff"/>
<g font-family="Segoe UI,Arial,sans-serif" fill="#172f46">
<text x="38" y="43" font-size="25" font-weight="700">Точность на валидации, %</text>
<path d="M750 34h36" stroke="#126f73" stroke-width="4"/>
<text x="797" y="40" font-size="16">Полная SNN</text>
<path d="M940 34h36" stroke="#b64b25" stroke-width="4" stroke-dasharray="8 4"/>
<text x="986" y="40" font-size="16">FiTS</text>
"##.to_string();
    for (panel, (task, title, epochs)) in tasks.iter().enumerate() {
        let left = 75. + panel as f64 * 537.;
        let x = |e: f64| left + 437. * (e - 1.) / (*epochs as f64 - 1.);
        let y = |pct: f64| 345. - 2.25 * pct;
        writeln!(
            svg,
            r#"<text x="{left}" y="92" font-size="21" font-weight="600">{title}</text>"#
        )
        .unwrap();
        for p in [0, 20, 40, 60, 80, 100] {
            let h = y(p as f64);
            writeln!(svg,r##"<path d="M{left} {h}h437" stroke="#d4dee7"/><text x="{}" y="{}" font-size="14" text-anchor="end">{p}</text>"##,left-11.,h+5.).unwrap();
        }
        for e in 1..=*epochs {
            if e != 1 && e % if *epochs == 12 { 2 } else { 4 } != 0 {
                continue;
            }
            writeln!(
                svg,
                r#"<text x="{}" y="370" font-size="14" text-anchor="middle">{e}</text>"#,
                x(e as f64)
            )
            .unwrap();
        }
        for (k, label, color) in runs {
            let p = model_dir(base, task).join(k);
            let selected = num(&fields(&p.join("summary.txt")), "best_epoch");
            let mut points = String::new();
            let mut mark = String::new();
            for row in csv(&p.join("epochs.csv"))
                .iter()
                .filter(|r| r["phase"] == "validation")
            {
                let e = num(row, "epoch");
                let a = 100. * num(row, "accuracy");
                write!(points, "{:.1},{:.1} ", x(e), y(a)).unwrap();
                if e == selected {
                    mark = format!(
                        r#"<circle cx="{:.1}" cy="{:.1}" r="5.5" fill="{color}" stroke="white" stroke-width="1.7"><title>{label} · эпоха {e} · {a:.2}%</title></circle>"#,
                        x(e),
                        y(a)
                    );
                }
            }
            let dash = if k == "fits" { "8 4" } else { "none" };
            writeln!(svg,r#"<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.2" stroke-linejoin="round" stroke-dasharray="{dash}"/>{mark}"#).unwrap();
        }
    }
    svg.push_str(r##"<text x="38" y="419" font-size="16" fill="#38516a">По горизонтали отложены эпохи. Точки отмечают выбранные веса. Для теста взят один чекпойнт на модель.</text>
</g></svg>"##);
    fs::write(base.join("validation.svg"), svg).unwrap();
}
