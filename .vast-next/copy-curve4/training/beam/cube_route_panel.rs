use super::{panel,Task,SEED};
pub(crate) fn select()->(Vec<Task>,Vec<Task>){
    let (v,t)=panel(SEED);
    if std::env::var("CUBE_ROUTE_PANEL").as_deref()==Ok("test"){
          let n=std::env::var("CUBE_PER_DEPTH").map_or(50,|x|x.parse().unwrap());
          assert!(n<=300);
          (v,t.chunks_exact(300).flat_map(|q|q[..n].iter().copied()).collect())
        }else{(v.clone(),v)}
}