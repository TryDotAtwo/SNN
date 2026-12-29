use std::{env,fs};
fn field<'a>(s:&'a str,key:&str)->&'a str {
    s.split_once(key).unwrap().1.split_whitespace().next().unwrap()
}
fn main() {
    env::set_current_dir(env::args().nth(1).unwrap()).unwrap();
    println!("topology,train_s,validation_mae_V,test_mae_V,test_raw_mae_V,test_rmse_V,median_us,p99_us,over250,n,centered_rms_V,train_kernel_median_us,train_kernel_p99_us");
    for arm in ["warp","block","weak","full"] {
        let log=fs::read_to_string(format!("{arm}/train.log")).unwrap();
        let val=log.split_once("active 7430 ").unwrap().1;
        let original=log.split_once("active 6933 ").unwrap().1;
        let timing=if arm=="warp"{fs::read_to_string("warp/block.log").unwrap()}else{log.clone()};
        let test=timing.split_once("active 6933 ").unwrap().1;
        let bytes=fs::read(format!("{arm}/baseline.bin")).unwrap();
        let n=bytes.len()/16;
        assert_eq!(n,13876);
        let mut sums=[0.;4];
        let mut square=0.;
        for (i,raw) in bytes.chunks_exact(4).enumerate(){
            let v=120.*(f32::from_le_bytes(raw.try_into().unwrap()) as f64-0.5);
            sums[i%4]+=v;
            square+=v*v;
        }
        let residual=square-sums.iter().map(|x|x*x/n as f64).sum::<f64>();
        let rms=(residual/(4*n) as f64).sqrt();
        println!("{arm},{},{},{},{},{},{},{},{},{n},{rms:.5},{},{}",field(&log,"training_seconds "),
            field(val,"gated "),field(test,"gated "),field(test,"raw_all "),field(test,"rmse "),
            field(test,"p50 "),field(test,"p99 "),field(test,"miss250 "),field(original,"p50 "),field(original,"p99 "));
    }
}
