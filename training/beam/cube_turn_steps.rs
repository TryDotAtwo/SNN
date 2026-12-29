//! Report teacher-forced ranks on identical move histories. Separate this
//! diagnostic from live search; none of the recorded paths feed training.
use std::{env,fs,path::Path};
fn main() {
    println!("mode,after,n,top1,top8,top1_pct,top8_pct");
    for file in env::args().skip(1) {
        let mode=Path::new(&file).file_stem().unwrap().to_str().unwrap().strip_suffix("_script").unwrap();
        let mut stats=[[0usize;3];6];
        let csv=fs::read_to_string(&file).unwrap();
        for line in csv.lines().skip(1) {
            let row:Vec<_>=line.split(',').collect();
            let step:usize=row[1].parse().unwrap();
            for (i,keep) in [step==0,step==1,step==2,step==3,row[2]=="1",step!=0].into_iter().enumerate() {
                if keep {
                    for j in 0..3 {stats[i][j]+=row[j+3].parse::<usize>().unwrap();}
                }
            }
        }
        for (label,[n,one,eight]) in ["root","first","second","third","last","nonroot"].into_iter().zip(stats) {
            println!("{mode},{label},{n},{one},{eight},{:.2},{:.2}",100.*one as f64/n as f64,100.*eight as f64/n as f64);
        }
    }
}
