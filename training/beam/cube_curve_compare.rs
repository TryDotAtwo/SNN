//! Post-hoc comparison with dense_reset, using only paired starts and outputs.
//! Run after cube_route_results on the directory holding paired/out.
use std::{collections::BTreeMap, env, fmt::Write, fs, path::Path};

fn probes(file: &Path) -> BTreeMap<(usize, String), (f64, usize, [f64; 18])> {
    let csv = fs::read_to_string(file).unwrap();
    let mut rows = BTreeMap::new();
    for line in csv.lines().skip(1) {
        let v: Vec<_> = line.split(',').collect();
        let logits: [f64; 18] = std::array::from_fn(|a| v[7 + a].parse().unwrap());
        let best = (0..18).reduce(|a, b| if logits[b] > logits[a] { b } else { a }).unwrap();
        let z = logits.iter().map(|x| (x - logits[best]).exp()).sum::<f64>().ln();
        let p = logits.map(|x| (x - logits[best] - z).exp());
        let key = (v[0].parse().unwrap(), v[2].to_string());
        assert!(rows.insert(key, (v[5].parse().unwrap(), best, p)).is_none());
    }
    rows
}
fn tasks(file: &Path) -> BTreeMap<String, (usize, bool)> {
    fs::read_to_string(file).unwrap().lines().skip(1).map(|line| {
        let v: Vec<_> = line.split(',').collect();
        let d = v[2].parse().unwrap();
        (v[1].to_owned(), (d, v[3].parse::<usize>().ok() == Some(d)))
    }).collect()
}
fn main() {
    let dir = env::args_os().nth(1).unwrap();
    let run = Path::new(&dir);
    let data = run.join("paired/out");
    let dense = probes(&data.join("mixed/dense_reset_probe.csv"));
    let mut csv = String::from("mode,probe_n,top1_same,mean_total_variation,mean_value_abs_error,n,gained,lost,delta_pp,lo95_pp,hi95_pp\n");
    for line in fs::read_to_string(run.join("search.csv")).unwrap().lines().skip(1) {
        let mut fields = line.split(',');
        let panel = fields.next().unwrap();
        let name = fields.next().unwrap();
        let folder = data.join(if name=="transgraph" { "trans" } else { "mixed" });
        let p = probes(&folder.join(format!("{name}_probe.csv")));
        assert_eq!(p.len(),dense.len());
        let (mut top,mut tv,mut mae)=(0,0.,0.);
        for (key,(v,a,y)) in &p {
            let (u,b,z)=&dense[key];
            top+=usize::from(a==b);
            tv+=y.iter().zip(z).map(|(a,b)| (a-b).abs()).sum::<f64>()*0.5;
            mae+=(u-v).abs();
        }
        let t=tasks(&folder.join(format!("{name}_{panel}_test.csv")));
        let base=tasks(&data.join(format!("mixed/dense_reset_{panel}_test.csv")));
        assert_eq!(t.len(),base.len());
        let mut strata=[[0f64;3];4];
        let (mut gained,mut lost)=(0,0);
        for (key,&(d,ok)) in &t {
            let (depth,ref_ok)=base[key];
            assert_eq!(depth,d);
            let x=(ok as i32-ref_ok as i32) as f64;
            gained+=usize::from(x>0.);
            lost+=usize::from(x<0.);
            let h=&mut strata[d-4];
            h[0]+=1.; h[1]+=x; h[2]+=x*x;
        }
        // Conditional on the two trained checkpoints. Equal depth quotas.
        let mut var=0.;
        for [n,sum,squares] in strata {
            assert_eq!(n as usize*4,t.len());
            var+=(squares-sum*sum/n)/(n-1.)/n/16.;
        }
        let delta=100.*(gained as f64-lost as f64)/t.len() as f64;
        let half=196.*var.sqrt();
        writeln!(csv,"{name},{},{top},{:.6},{:.6},{},{gained},{lost},{delta:.3},{:.3},{:.3}",
            p.len(),tv/p.len() as f64,mae/p.len() as f64,t.len(),delta-half,delta+half).unwrap();
    }
    fs::write(run.join("agreement.csv"),csv).unwrap();
}
