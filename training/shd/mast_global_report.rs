use std::{fs,env};
fn read(path:&str)->Vec<f64>{
 let bytes=fs::read(path).unwrap();
 assert_eq!(bytes.len(),13876*4*4);
 bytes.chunks_exact(4).map(|v|120.*(f32::from_le_bytes(v.try_into().unwrap()) as f64-0.5)).collect()
}
fn field<'a>(s:&'a str,name:&str)->&'a str{s.split_once(name).unwrap().1.split_whitespace().next().unwrap()}
fn main(){
 env::set_current_dir(env::args().nth(1).unwrap()).unwrap();
 println!("head,mode,raw_mae_V,gated_mae_V,rmse_V,change_V,mean_abs_V,channel_centered_rms_V,p50_us,p99_us,over250");
 for arm in ["legacy","whole"]{
  let base=read(&format!("{arm}/baseline.bin"));
  for mode in ["baseline","0","1","2","4","7","8","16","24","31","32","64","95","127","reset"]{
   let y=read(&format!("{arm}/{mode}.bin"));
   let log=fs::read_to_string(format!("{arm}/{}.log",if mode=="baseline"{"train"}else{mode})).unwrap();
   let test=log.rsplit_once("active 6933 ").unwrap().1;
   let mut mean=[0.;4];let mut diff=0.;let mut abs=0.;let n=y.len() as f64;
   for (i,&v) in y.iter().enumerate(){
    mean[i%4]+=v*4./n;diff+=(v-base[i]).abs()/n;abs+=v.abs()/n;
   }
   let sd=(y.iter().enumerate().map(|(i,v)|(v-mean[i%4]).powi(2)).sum::<f64>()/n).sqrt();
   println!("{arm},{mode},{},{},{},{diff:.6},{abs:.6},{sd:.6},{},{},{}",field(test,"raw_all "),field(test,"gated "),field(test,"rmse "),field(test,"p50 "),field(test,"p99 "),field(test,"miss250 "));
  }
 }
}
