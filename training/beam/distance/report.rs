//! rustc --edition 2021 training/beam/distance/report.rs. Run from the repo root.
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path};
#[allow(dead_code)]
#[path = "../cube_pilot_graph.rs"]
mod cube3;
#[allow(dead_code)]
#[path = "../scale/graph4.rs"]
mod cube4;
mod view;
const ROOT: &str = "results/beam/distance";
fn rows(p: &str) -> Vec<Vec<String>> {
    fs::read_to_string(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .lines()
        .skip(1)
        .map(|s| s.split(',').map(str::to_owned).collect())
        .collect()
}
fn n(s: &str) -> usize {
    s.parse().unwrap()
}
fn f(s: &str) -> f64 {
    s.parse().unwrap()
}
struct Run {
    model: &'static str,
    gpu: usize,
    width: usize,
    data: Vec<Vec<String>>,
    ms: f64,
}
impl Run {
    fn from(
        path: &str,
        model: &'static str,
        gpu: usize,
        width: usize,
        starts: &[Vec<String>],
    ) -> Self {
        let data = rows(path);
        assert_eq!(data.len(), starts.len(), "{path}");
        for (r, s) in data.iter().zip(starts) {
            // For the new wide runs, count a recorded solution only when
            // its actual action sequence takes the held input to the goal.
            if gpu == 3070 && !r[3].is_empty() {
                let actions = r[6].split_whitespace().map(|a| a.parse::<u8>().unwrap());
                assert_eq!(actions.clone().count(), n(&r[3]));
                let solved = match s[2].len() {
                    48 => {
                        let board: cube3::State = s[2].as_bytes().try_into().unwrap();
                        actions.fold(board.map(|x| x - b'0'), cube3::apply_move) == cube3::GOAL
                    }
                    96 => {
                        let board: cube4::State = s[2].as_bytes().try_into().unwrap();
                        actions.fold(board.map(|x| x - b'0'), cube4::apply_move) == cube4::GOAL
                    }
                    _ => false,
                };
                assert!(solved, "invalid path in {path}, id {}", s[0]);
            }
            assert!(
                r[0] == s[0] && r[1] == s[2] && r[2] == s[1],
                "different start in {path} at {}",
                s[0]
            );
        }
        let ms = data.iter().map(|a| f(&a[5])).sum::<f64>() / data.len() as f64;
        Self {
            model,
            gpu,
            width,
            data,
            ms,
        }
    }
    fn key(&self) -> String {
        format!("{}_w{}_rtx{}", self.model, self.width, self.gpu)
    }
}
fn main() {
    let mut summary="side,panel,epoch,model,width,gpu,scramble,n,solved,mean_steps_solved,parents,total_s,ms_per_start,us_per_parent,closest_time\n".to_owned();
    let mut pairs="side,panel,epoch,snn_width,transformer_width,both,only_snn,only_transformer,neither,mean_length_snn_both,mean_length_transformer_both,transformer_over_snn_time,closest_time\n".to_owned();
    let mut search="side,panel,epoch,model,width,gpu,id,state,scramble_length,solved,solution_length,ms,parents,actions\n".to_owned();
    let mut training =
        "side,epoch,model,n,updates,seconds,examples_per_s,policy_ce,walk_length_rmse,top1,order\n"
            .to_owned();
    for side in [3, 4] {
        let m = if side == 3 { 18 } else { 36 };
        let dir = format!("{ROOT}/{side}/paired");
        let base = format!("results/beam/scale/fresh{side}/out");
        let mut orders = BTreeMap::new();
        for (model, folder) in [
            ("Transformer", format!("{dir}/out/trans")),
            ("SNN", format!("{ROOT}/{side}/snn/out/joint")),
        ] {
            let logs = fs::read_to_string(format!("{folder}/fit.log")).unwrap();
            let stamps = logs
                .lines()
                .filter(|l| l.starts_with("extended_epoch="))
                .map(|l| {
                    let ep = n(l
                        .split_whitespace()
                        .next()
                        .unwrap()
                        .split('=')
                        .last()
                        .unwrap());
                    (ep, l.split("order=").last().unwrap())
                })
                .collect::<BTreeMap<_, _>>();
            let fit = rows(&format!("{folder}/epochs.csv"));
            for r in fit {
                let e = n(&r[0]);
                let k = stamps[&e];
                if let Some(old) = orders.insert(e, k.to_owned()) {
                    assert_eq!(old, k);
                }
                writeln!(
                    training,
                    "{side},{e},{model},{},{},{},{:.2},{},{},{},{k}",
                    r[1],
                    n(&r[1]) / 32,
                    r[2],
                    f(&r[1]) / f(&r[2]),
                    r[3],
                    r[4],
                    r[5]
                )
                .unwrap();
            }
        }
        for panel in ["test", "val"] {
            let validation = panel == "val";
            let starts = rows(&if validation {
                format!("{dir}/out/validation{m}.csv")
            } else {
                format!("{base}/hard{m}.csv")
            });
            let mut runs: BTreeMap<usize, Vec<Run>> = BTreeMap::new();
            if !validation {
                for (arm, model) in [("joint", "SNN"), ("trans", "Transformer")] {
                    runs.entry(24).or_default().push(Run::from(
                        &format!("{base}/long/{arm}_long_w256_test.csv"),
                        model,
                        4090,
                        256,
                        &starts,
                    ));
                }
            }
            for entry in fs::read_dir(format!("{dir}/metrics")).unwrap() {
                let path = entry.unwrap().path();
                let filename = path.file_name().unwrap().to_str().unwrap();
                let Some(tag) = filename.strip_suffix("_test.csv") else {
                    continue;
                };
                let tag = tag.replace("trans_e24_", "trans_test_e24_");
                let p = tag.split('_').collect::<Vec<_>>();
                if p[1] != panel {
                    continue;
                }
                let e = n(&p[2][1..]);
                let w = n(&p[3][1..]);
                let model = if p[0] == "joint" {
                    "SNN"
                } else {
                    "Transformer"
                };
                runs.entry(e).or_default().push(Run::from(
                    path.to_str().unwrap(),
                    model,
                    3070,
                    w,
                    &starts,
                ));
            }
            let mut wide = "start,scramble_length,scramble_moves,state".to_string();
            let mut lines = starts
                .iter()
                .map(|s| format!("{},{},{},{}", s[0], s[1], s[3], s[2]))
                .collect::<Vec<_>>();
            for (e, v) in &mut runs {
                v.sort_by_key(|a| (a.model, a.width));
                let base_width = if validation { 64 } else { 256 };
                let snn = v.iter().find(|a| a.model == "SNN" && a.width == base_width);
                let closest = snn.and_then(|s| {
                    if *e == 80 && !validation {
                        v.iter()
                            .filter(|t| t.model == "Transformer")
                            .min_by(|x, y| (x.ms - s.ms).abs().total_cmp(&(y.ms - s.ms).abs()))
                            .map(|t| t.width)
                    } else {
                        None
                    }
                });
                for a in v.iter() {
                    let gpu = a.gpu;
                    let width = a.width;
                    let model = a.model;
                    let selected = if closest.is_some()
                        && ((model == "SNN" && width == base_width)
                            || (model == "Transformer" && closest == Some(width)))
                    {
                        "yes"
                    } else {
                        ""
                    };
                    let key = a.key();
                    write!(wide, ",e{e}_{key}_length,e{e}_{key}_ms").unwrap();
                    for (i, r) in a.data.iter().enumerate() {
                        write!(lines[i], ",{},{}", r[3], r[5]).unwrap();
                        writeln!(
                            search,
                            "{side},{panel},{e},{model},{width},{gpu},{},{},{},{},{},{},{},{}",
                            r[0],
                            r[1],
                            r[2],
                            usize::from(!r[3].is_empty()),
                            r[3],
                            r[5],
                            r[4],
                            r[6]
                        )
                        .unwrap();
                    }
                    let lengths = if validation {
                        vec![0, 50, 75, 100]
                    } else {
                        vec![0, 10, 15, 25, 50]
                    };
                    for k in lengths {
                        let group = a
                            .data
                            .iter()
                            .filter(|r| k == 0 || n(&r[2]) == k)
                            .collect::<Vec<_>>();
                        let solved = group.iter().filter(|x| !x[3].is_empty()).count();
                        let sum = group
                            .iter()
                            .filter(|x| !x[3].is_empty())
                            .map(|x| n(&x[3]))
                            .sum::<usize>();
                        let elapsed = group.iter().map(|x| f(&x[5])).sum::<f64>();
                        let parents = group.iter().map(|x| n(&x[4])).sum::<usize>();
                        let len = avg(sum, solved);
                        let name = if k == 0 { "all".into() } else { k.to_string() };
                        let count = group.len();
                        writeln!(summary,"{side},{panel},{e},{model},{width},{gpu},{name},{count},{solved},{len},{parents},{:.4},{:.3},{:.4},{selected}",elapsed/1000.,elapsed/count as f64,1000.*elapsed/parents as f64).unwrap();
                    }
                }
                for s in v.iter().filter(|a| a.model == "SNN") {
                    for t in v.iter().filter(|a| {
                        a.model == "Transformer" && (s.width == base_width || a.width == s.width)
                    }) {
                        let mut counts = [0; 4];
                        let mut ls = 0;
                        let mut lt = 0;
                        for (x, y) in s.data.iter().zip(&t.data) {
                            let flag =
                                usize::from(x[3].is_empty()) + 2 * usize::from(y[3].is_empty());
                            counts[flag] += 1;
                            if flag == 0 {
                                ls += n(&x[3]);
                                lt += n(&y[3]);
                            }
                        }
                        let [both, only_t, only_s, neither] = counts;
                        let ratio = if s.gpu == t.gpu {
                            format!("{:.5}", t.ms / s.ms)
                        } else {
                            String::new()
                        };
                        let mark = if s.width == base_width && closest == Some(t.width) {
                            "yes"
                        } else {
                            ""
                        };
                        writeln!(pairs,"{side},{panel},{e},{},{},{both},{only_s},{only_t},{neither},{},{},{ratio},{mark}",s.width,t.width,avg(ls,both),avg(lt,both)).unwrap();
                    }
                }
            }
            fs::write(
                format!("{ROOT}/{side}/{panel}_starts.csv"),
                format!("{wide}\n{}\n", lines.join("\n")),
            )
            .unwrap();
        }
    }
    for (name, csv) in [
        ("search", summary),
        ("paired", pairs),
        ("details", search),
        ("training", training),
    ] {
        fs::write(Path::new(ROOT).join(format!("{name}.csv")), csv).unwrap();
    }
    view::render();
}
fn avg(s: usize, n: usize) -> String {
    if n == 0 {
        String::new()
    } else {
        format!("{:.2}", s as f64 / n as f64)
    }
}
