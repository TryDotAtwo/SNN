//! After inference only. Run with results/beam/cube3/route25 as argument.
//! Every comparison joins on actual start state and certified distance.
use std::{collections::BTreeMap, env, fs, path::{Path,PathBuf}, fmt::Write};

struct Run {
    ms:f64, us:f64, parents:usize, active:f64, fixed:f64,
    // (optimal, solved, elapsed_ms)
    tasks:BTreeMap<(String,usize),(bool,bool,f64)>
}
fn one(path:PathBuf)->Vec<String> {
    fs::read_to_string(path).unwrap().lines().nth(1).unwrap().split(',').map(str::to_owned).collect()
}
fn read(dir:&Path, name:&str) -> Run {
    let s=one(dir.join(format!("{name}_summary.csv")));
    let path = dir.join(format!("{name}_work.csv"));
    let active=if path.exists() {
        let w=one(path);
        w[2].parse::<f64>().unwrap()/w[1].parse::<f64>().unwrap()
    } else {0.};
    let base = name.trim_end_matches("_new").trim_end_matches("_confirm")
        .trim_end_matches("_curve").trim_end_matches("_large");
    let fixed=one(dir.join(format!("{base}_probe.time.csv")));
    let mut tasks=BTreeMap::new();
    for row in fs::read_to_string(dir.join(format!("{name}_test.csv"))).unwrap().lines().skip(1){
        let r:Vec<_>=row.split(',').collect();
        let depth=r[2].parse::<usize>().unwrap();
        let len=r[3].parse::<usize>().ok();
        assert!(tasks.insert((r[1].to_owned(),depth),(len==Some(depth),len.is_some(),r[5].parse().unwrap())).is_none());
    }
    assert_eq!(tasks.len(),s[1].parse::<usize>().unwrap());
    Run{ms:s[7].parse().unwrap(),us:s[8].parse().unwrap(),parents:s[5].parse().unwrap(),active,
        fixed:fixed[2].parse().unwrap(),tasks}
}
fn main(){
    let dest=PathBuf::from(env::args_os().nth(1).expect("results directory"));
    let mut search=String::from("panel,mode,n,optimal,solved,parents,ms_per_task,us_per_parent,active_blocks,us_fixed_child,depth4,depth5,depth6,depth7\n");
    let mut pairs=String::from("panel,mode,reference,both,gained,lost,neither,delta_optimal,ms_saved_percent,fixed_saved_percent\n");
    let panels = [("old",""),("fresh","_new"),("confirm","_confirm"),("curve","_curve"),("large","_large")];
    for (panel,suffix) in panels {
        let mut runs=BTreeMap::new();
        for sub in fs::read_dir(dest.join("paired/out")).unwrap().flatten() {
            if !sub.path().is_dir(){continue}
            for f in fs::read_dir(sub.path()).unwrap().flatten(){
                let fname=f.file_name().into_string().unwrap();
                let Some(name)=fname.strip_suffix("_summary.csv") else {continue};
                let actual = panels.iter().skip(1).find(|(_,s)|name.ends_with(s)).map_or("", |(_,s)|*s);
                if actual != suffix { continue }
                let run=read(&sub.path(),name);
                runs.insert(name.trim_end_matches(suffix).to_string(),run);
            }
        }
        for (mode,t) in &runs {
            let mut d=[0usize;4];let mut solved=0;
            for ((_,depth),&(opt,ok,_)) in &t.tasks {d[depth-4]+=opt as usize;solved+=ok as usize}
            writeln!(search,"{panel},{mode},{},{},{solved},{},{:.5},{:.4},{:.3},{:.5},{},{},{},{}",t.tasks.len(),d.iter().sum::<usize>(),t.parents,t.ms,t.us,t.active,t.fixed,d[0],d[1],d[2],d[3]).unwrap();
            for (other,u) in &runs {
                if mode==other {continue}
                let mut h=[0usize;4];
                for (key,item) in &t.tasks {
                    h[(item.0 as usize)*2+u.tasks[key].0 as usize]+=1;
                }
                writeln!(pairs,"{panel},{mode},{other},{},{},{},{},{},{:.3},{:.3}",h[3],h[2],h[1],h[0],h[2] as isize-h[1] as isize,100.*(1.-t.ms/u.ms),100.*(1.-t.fixed/u.fixed)).unwrap();
            }
        }
    }
    fs::write(dest.join("search.csv"),search).unwrap();
    fs::write(dest.join("paired-outcomes.csv"),pairs).unwrap();
}
