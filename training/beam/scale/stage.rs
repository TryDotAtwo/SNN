//! Prepare an experiment in a disposable copy of the training sources.
//! The base scripts and other experiments are not changed in the checkout.
use std::fs;
fn edit(file: &str, f: impl FnOnce(&mut String)) {
    let file = format!("training/{file}");
    let mut s = fs::read_to_string(&file).unwrap().replace("\r\n", "\n");
    f(&mut s);
    fs::write(file, s).unwrap();
}
fn sub(s: &mut String, a: &str, b: &str) {
    assert!(s.contains(a), "missing: {a}");
    *s = s.replace(a, b);
}
fn span(s: &mut String, a: &str, b: &str, src: &str) {
    let i = s.find(a).unwrap_or_else(|| panic!("missing {a}"));
    let j = i + s[i..].find(b).unwrap_or_else(|| panic!("missing {b}"));
    s.replace_range(i..j, src);
}
fn main() {
    let n = std::env::args().nth(1).unwrap();
    assert!(n == "3" || n == "4");
    assert!(
        std::path::Path::new(".cube-experiment-copy").is_file(),
        "run in a fresh private source copy"
    );
    edit("beam/cube_pilot_graph.rs", |s| {
        span(
            s,
            "pub fn panel(",
            "// Continue the same",
            include_str!("fresh.rs"),
        );
        span(
            s,
            "#[derive(Clone, Debug)]\npub struct Sample",
            "/// One score vector",
            "",
        );
    });
    edit("beam/cube_route_panel.rs", |s| {
        *s = r#"use super::{panel,Task,SEED};
pub(crate) fn select()->(Vec<Task>,Vec<Task>){
    let (v,t)=panel(SEED);
    if std::env::var("CUBE_ROUTE_PANEL").as_deref()==Ok("test"){(v,t)}else{(v.clone(),v)}
}"#
        .into()
    });
    edit("beam/cube_pilot.rs", |s| {
        sub(s, "BASE_EPOCHS: usize = 10;", "BASE_EPOCHS: usize = 24;");
        sub(s, ".take(1 + WIDTH * (task.depth - 1))", ".take(0)");
    });
    let batch = fs::read_to_string("training/beam/cube_batch.rs").unwrap();
    let segments =
        &batch[batch.find("fn segment_batch(").unwrap()..batch.find("pub(super) fn fit(").unwrap()];
    edit("beam/cube_batch.rs", |s| {
        sub(
            s,
            "if gate_only.is_none() { net.save(dir, \"final\"); }",
            r#"if gate_only.is_none() {
            net.save(dir,"final");
            if [1,2,4,6,8,10,12,16,20,24].contains(&epoch){
                let d=dir.join(format!("e{epoch}"));
                fs::create_dir_all(&d).unwrap();
                for f in ["final.f32le","final.io","weights.bin"]{fs::copy(dir.join(f),d.join(f)).unwrap();}
            }
        }"#,
        );
    });
    edit("beam/cube_matched.rs", |s| {
        s.push_str(segments);
        sub(
            s,
            "let mut best = None;",
            "let mut boundary_rng = SEED ^ 0x35a18ef4759102bb;",
        );
        sub(
            s,
            "let order = epoch_order(ds.len(), epoch, by_walk);",
            r#"let mut order = epoch_order(ds.len(), epoch, by_walk);
            for batch in order.chunks_exact_mut(BATCH){segment_batch(batch,&mut boundary_rng,true);}"#,
        );
        span(
            s,
            "            let rep = evaluate_scorer(&val,",
            "            self.checkpoint(&dir.join(\"final.bin\"), true);",
            r#"            let row=format!("{epoch},{n},{secs:.6},{:.6},{:.6},{:.6},,,,,",l.cross_entropy/n,(l.squared/n).sqrt(),l.hit as f64/n);
            writeln!(file,"{row}").unwrap();println!("{row}");
            if [1,2,4,6,8,10,12,16,20,24].contains(&epoch){
                let d=dir.join(format!("e{epoch}"));fs::create_dir_all(&d).unwrap();
                self.checkpoint(&d.join("final.bin"),true);
            }
"#,
        );
    });
    edit("shd/cube_path_driver.cuh", |s| {
        sub(
            s,
            "const bool resume=!root && path_memory_;",
            "const bool resume=!root && path_memory_ && !std::getenv(\"CUBE_FRESH_CORE\");",
        );
    });
    if n == "4" {
        cube4();
    }
}

// Only the dense joint path is used. No 48-bit patch routing or rank loss.
fn cube4() {
    edit("beam/cube_pilot_graph.rs", |s| {
        span(
            s,
            "pub type State",
            "pub fn moves(",
            include_str!("graph4.rs"),
        );
        sub(s, "z % 18", "z % 36");
        sub(s, "z % 15", "z % 33");
    });
    edit("beam/cube_pilot.rs", |s| {
        sub(s, "[0u8; 48]", "[0u8; 96]");
        sub(s, "len() == 48", "len() == 96");
        sub(s, ".count(), 8)", ".count(), 16)");
    });
    edit("beam/cube_turn.rs", |s| {
        sub(s, "[0u8; 48]", "[0u8; 96]");
        sub(s, "i < 48", "i < 96");
    });
    edit("beam/cube_transformer.rs", |s| {
        sub(s, "SLOTS: usize = 8", "SLOTS: usize = 16");
        sub(s, "MOVES: usize = 18", "MOVES: usize = 36");
    });
    edit("beam/cube_pure.rs", |s| {
        sub(s, "48 * 6 * R", "96 * 6 * R");
        sub(s, "0.22;", "(0.22 / 2f32.sqrt());");
    });
    edit("beam/cube_native.rs", |s| {
        sub(s, "48", "96");
        sub(s, "19", "37");
        sub(s, "289*", "577*");
    });
    edit("beam/cube_batch.rs", |s| {
        sub(s, "; 48]", "; 96]");
        sub(s, "WIDTH_OUT == 19", "WIDTH_OUT == 37");
    });
    edit("beam/cube_matched.rs", |s| {
        sub(s, "; 48]", "; 96]");
        sub(s, "MOVES == 18", "MOVES == 36");
    });
    edit("beam/cube_matched.cu", |s| {
        sub(s, "E=D/8", "E=D/16");
        sub(s, "E==64", "E==32");
        sub(s, "J=528, O=19", "J=736, O=37");
        sub(s, "COUNT==3750227", "COUNT==4406629");
        sub(s, "48", "96");
        span(
            s,
            "    int j=threadIdx.x,i=blockIdx.x*O+j;",
            "}\n__global__ void adam",
            r#"    const int j=threadIdx.x;
    const int base=blockIdx.x*O;
    float x=scores[base+j], y=j+32<O-1?scores[base+j+32]:-CUDART_INF_F;
    float mx=fmaxf(x,y);
    #pragma unroll
    for(int s=16;s;s/=2)mx=fmaxf(mx,__shfl_xor_sync(MASK,mx,s));
    float a=expf(x-mx),b=expf(y-mx),sum=reduce(a+b);
    grad[base+j]=(a/sum-target[base+j])/B;
    if(j+32<O-1)grad[base+j+32]=(b/sum-target[base+j+32])/B;
    if(j+32==O-1)grad[base+j+32]=8.f*(scores[base+j+32]-target[base+j+32])/B;
"#,
        );
    });
    edit("shd/shd_full_cuda.cu", |s| {
        sub(s, "color[48]", "color[96]");
        sub(s, "cube_outputs = 19", "cube_outputs = 37");
        sub(s, "weights[288*n + roi]", "weights[576*n + roi]");
        sub(s, "i < 48;", "i < 96;");
        sub(s, "input, 289*shape", "input, 577*shape");
    });
    edit("shd/instrument_native.rs", |s| {
        sub(s, "warp < 9", "warp < 18");
        sub(s, "(tick / 25)*288", "(tick / 25)*576");
        sub(s, "blockIdx.y*9+warp", "blockIdx.y*18+warp");
    });
    edit("shd/cube_train_io.cuh", |s| {
        sub(s, "stickers = 48", "stickers = 96");
        sub(s, "actions = 18", "actions = 36");
        sub(s, "outputs <= 32", "outputs == 37");
        sub(s, "288422", "575846");
        sub(s, "37943", "73889");
        span(
            s,
            "    const float y = lane < outputs",
            "    if (f < features) {",
            r#"    // 36 moves and a value need two register lanes per thread.
    // This experiment uses only cross entropy and the squared value loss.
    const int second=lane+32;
    float x=scores[lane],y=second<actions?scores[second]:-3.402823466e+38f;
    float peak=fmaxf(x,y);
    #pragma unroll
    for(int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,d));
    float a=expf(x-peak),b=expf(y-peak),z=a+b;
    #pragma unroll
    for(int d=16;d;d>>=1) z+=__shfl_xor_sync(full,z,d);
    float g0=loss_weight*(a/z-targets[lane]);
    float g1=second<actions?b/z-targets[second]:0.f;
    if(second==actions) g1=value_weight*(scores[actions]-targets[actions])*value_scale;
    g1*=loss_weight;
    if(f<outputs)saved_grad[f]=f<32?g0:g1;
    float grad=0;
    #pragma unroll
    for(int i=0;i<outputs;i++){
        float da=__shfl_sync(full,i<32?g0:g1,i&31);
        if(f<features)grad=fmaf(da,head[i*features+f],grad);
    }
"#,
        );
    });
    edit("shd/cube_event_fit.cuh", |s| {
        sub(s, "sites=48", "sites=96");
        sub(s, "moves=18", "moves=36");
        span(
            s,
            "    const float x=logits[j]",
            "}\n\n// One CTA",
            r#"    const float x=logits[j],y=logits[j+32],z=logits[j+64];
    float peak=fmaxf(x,fmaxf(y,z));
    #pragma unroll
    for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(all,peak,d));
    const float a=expf(x-peak),b=expf(y-peak),c=expf(z-peak);
    float sum=a+b+c;
    #pragma unroll
    for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(all,sum,d);
    weights[j]=a/sum; weights[j+32]=b/sum; weights[j+64]=c/sum;
"#,
        );
        span(
            s,
            "    const float p=w[j]",
            "}\n\n__global__ void update",
            r#"    float p[3],dp[3]={};
    for(int k=0;k<3;k++)p[k]=w[j+k*32];
    for(int t=1;t<batch;++t) {
        if((starts&(1u<<t)) || command(boards,t)!=action)continue;
        const uint8_t* src=labels+(t-1)*sites;
        const uint8_t target=labels[t*sites+dst];
        float a[3],mass=0.f;
        for(int k=0;k<3;k++){a[k]=src[lane+k*32]==target?p[k]:0.f;mass+=a[k];}
        #pragma unroll
        for(int d=16;d;d>>=1)mass+=__shfl_xor_sync(all,mass,d);
        if(mass>0.f)for(int k=0;k<3;k++)dp[k]+=p[k]-a[k]/mass;
    }
    for(int k=0;k<3;k++)grad[j+32*k]=fmaf(scale,dp[k],grad[j+32*k]);
"#,
        );
    });
    edit("shd/cube_train_driver.cuh", |s| {
        sub(s, "batch*48", "batch*96")
    });
    edit("shd/cube_path_driver.cuh", |s| {
        sub(s, "48", "96");
        sub(s, "288", "576");
        sub(s, "289*n", "577*n");
        sub(s, "18", "36");
        sub(s, "9*path25::steps", "18*path25::steps");
        sub(s, "code[1]>=3", "code[1]>=6");
        sub(s, ")*4.f+noise(rng)", ")*4.703746f+noise(rng)");
        sub(s, "changed|=1ull<<p;", "if(p<64) changed|=1ull<<p;");
        sub(
            s,
            "void path_bind() {",
            r#"void path_bind() {
    if(std::getenv("CUBE_TURN_MAP") || std::getenv("CUBE_EVENT_BLOCKS") ||
        std::getenv("CUBE_SPIKE_PACK") || path25::local_mode()) throw std::runtime_error("4x4 only supports dense event cells");"#,
        );
    });
    edit("shd/cube_path.cuh", |s| {
        sub(s, "48", "96");
        sub(s, "288", "576");
        sub(s, "18", "36");
        sub(s, "(1ull<<96)-1", "~0ull");
        sub(s, "sizeof(Events)<1024", "sizeof(Events)<2048");
        sub(s, "src[9]", "src[18]");
        sub(s, "next[9]", "next[18]");
        sub(s, "<9)", "<18)");
        sub(s, "b*9+", "b*18+");
        sub(s, "g<9;", "g<18;");
        sub(s, "seed[9*b", "seed[18*b");
        sub(s, "k=0;k<3;++k", "k=0;k<6;++k");
    });
}
