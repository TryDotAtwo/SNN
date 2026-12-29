use std::{env,fs};
fn field<'a>(s:&'a str,k:&str)->&'a str{s.split_once(k).unwrap().1.split_whitespace().next().unwrap()}
fn main(){
 env::set_current_dir(env::args().nth(1).unwrap()).unwrap();
 let mut per_shot=String::from("pct,cut,shot,population\n");
 println!("pct,inhibitory,edges,training_s,mae_V,raw_mae_V,rmse_V,p50_us,p99_us,rate,within,block,far,population,cut_rate,cut_within,cut_block,cut_far,cut_population");
 for i in [0,10,20,35,50]{
  let t=fs::read_to_string(format!("{i}/train.log")).unwrap();
  let test=t.split_once("active 6933 ").unwrap().1;
  let dt=if i==0{"83.8479"}else{field(&t,"training_seconds ")};
  print!("{i},{},{},{dt}",field(&t,"inhibitory "),field(&t," edges "));
  for f in ["gated ","raw_all ","rmse ","p50 ","p99 "]{print!(",{}",field(test,f));}
  for cut in [0,24]{
   let log=fs::read_to_string(format!("{i}/sync{cut}.log")).unwrap();
   for row in log.lines().filter(|s|s.starts_with("shot ")){
    let v:Vec<_>=row.split_whitespace().collect();
    let ratio=v[5].parse::<f64>().unwrap()/v[2].parse::<f64>().unwrap();
    per_shot.push_str(&format!("{i},{cut},{},{ratio:.5}\n",v[1]));
   }
   let s=log.split_once("sync rate ").unwrap().1;
   print!(",{}",s.split_whitespace().next().unwrap());
   for f in ["within ","block ","far ","population "]{print!(",{}",field(s,f));}
  }
  println!();
 }
 fs::write("ei_shots.csv",per_shot).unwrap();
}
