"""Factorial connectivity ablation on a fixed, already trained SHD checkpoint.

This script makes a disposable copy of the training sources only. It does
not mutate the reference tree. Requires the original build_full.sh preparation
in BUILD and a compiler with the same SHD_INFERENCE_SCHEDULE and arch.
"""
from pathlib import Path
import argparse, os, random, shutil, subprocess, sys, tempfile

here = Path(__file__).resolve().parents[2]
names = ('tensor_loop', 'tensor_to_cuda', 'cuda_to_tensor', 'same_block', 'cross_block')
all_on = (1 << len(names))-1

# Intervene after the normal parameter quantizers. Setting route master
# weights to zero before encoding would silently leave every edge at >= 1.
patch = r"""
        if (const char* control = std::getenv("SNN_RETAIN")) {
            unsigned mask = std::stoul(control);
            if (mask >= 32 || !regional_ || continuous_ || lattice_)
                throw std::invalid_argument("expected full-adaptive benchmark");
            std::vector<float> coeff(shape::parameters);
            effective_weights_.download(coeff.data(),coeff.size());
            size_t nz[3]={}, kept[3]={};
            for (int i=0;i<shape::parameters;++i) {
                int j=i%shape::slab_stride;
                int group=j<shape::tensor_bias_offset ? 0 :
                    (j>=shape::cuda_weight_offset && j<shape::cuda_bias_offset) ? 1 :
                    (j>=shape::cuda_return_offset) ? 2 : -1;
                if (group<0) continue;
                nz[group]+=coeff[i]!=0;
                if (!(mask & (1u<<group))) coeff[i]=0;
                kept[group]+=coeff[i]!=0;
            }
            effective_weights_.upload(coeff.data(),coeff.size());
            std::vector<unsigned> rec(shape::warps*full_shd::transport_plan_stride);
            plan_.download(rec.data(),rec.size());
            size_t arcs[2]={}, live[2]={}, mass[2]={};
            for (int w=0;w<shape::warps;w++) {
                const int record=w*full_shd::transport_plan_stride;
                for (int j=4;j<full_shd::transport_plan_stride;++j) {
                    unsigned &route=rec[record+j];
                    unsigned side=route>>31;
                    unsigned q=route & ((1u<<21)-1);
                    unsigned a=q & 1023u, b=(q>>10)&1023u, c=q>>20;
                    size_t n=(a!=0)+(b!=0)+(c!=0);
                    arcs[side]+=n;
                    mass[side]+=a+b+c;
                    if (mask & (1u<<(3+side))) live[side]+=n;
                    else route^=q; // retain address fields, source lists and relay traffic
                }
            }
            if (arcs[0]+arcs[1]!=size_t(weight_count_-edge_offset()))
                throw std::runtime_error("incomplete edge intervention");
            plan_.upload(rec.data(),rec.size());
            std::fprintf(stderr,"FACTORS,%u,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
                mask,nz[0],nz[1],nz[2],arcs[0],arcs[1],mass[0],mass[1],kept[0],kept[1],kept[2],live[0],live[1]);
        }
"""
def change(s, old, new):
    if s.count(old)!=1:raise ValueError('unexpected source for '+old[:60])
    return s.replace(old,new)


def clocked_header(file):
    """Transport-only intervention in the generated inference header."""
    src='#include <cooperative_groups.h>\n'+file.read_text()
    ns=src.index('template<int Regions, bool Trace')
    src=src[:ns]+'''__device__ __noinline__ void join_global_step() {
    cooperative_groups::this_grid().sync();
}
'''+src[ns:]
    first=src.index('                if ((Relay || period != 0) && lane == 0)')
    last=src.index('        const auto recurrence',first)
    src=src[:first]+'''                if (!lane) global_boxes[(tick & 1u)*region_graph::roi_count + first_roi + region]=my_mask[region];
            }
        }
        join_global_step();
        auto get_packet=[&](unsigned route){
            const unsigned slot=(route>>route_slot_shift)&route_slot_limit;
            const unsigned origin=(route & remote_flag)?0u:plan[2];
            return route ? global_boxes[(tick & 1u)*region_graph::roi_count + origin + slot] : 0u;
        };
        const unsigned raw_a=get_packet(route_a),raw_b=SecondRow?get_packet(route_b):0u;
'''+src[last:]
    # Cooperating service warp participates in every full-grid barrier.
    pre=src.index('        if (local_warp == block_warps) {')
    tail=src.index('    // A warp chooses',pre)
    src=src[:pre]+'''        if (local_warp == block_warps) {
            for(unsigned tick=0;tick<ticks;tick++)join_global_step();
            return;
        }
    }
'''+src[tail:]
    file.write_text(src)

def build(target,clock):
    # Preserve the .cu inference kernel, readout, Rust evaluator and scheduling
    # of inputs; add a record of the single-example correct/incorrect decisions.
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for f in here.iterdir():
            if f.name!='training':(root/f.name).symlink_to(f)
        t=root/'training'/'shd'
        shutil.copytree(here/'training'/'shd',t)
        for f in (here/'training').iterdir():
            if f.name!='shd':(t.parent/f.name).symlink_to(f)
        cpp=t/'shd_full_cuda.cu'
        old='CUDA_CHECK(full_shd::encode_transport(transport_regions_.get(), transport_edges_.get(), weights_.get() + edge_offset(), plan_.get()));'
        cpp.write_text(change(cpp.read_text(),old,old+'\n'+patch))
        if clock:
            cpp.write_text(change(cpp.read_text(),'boxes_{full_shd::native_mailbox_words()}', 
                                  'boxes_{2*full_shd::native_mailbox_words()}'))
            # Preserve the build flags and all other components.
            clocked_header(target/'region_inference_device.cuh')
            script=t/'build_full.sh'
            old='if [[ ${2:-} == inference ]]; then\n    prepare_inference\n'
            script.write_text(change(script.read_text(),old,'if [[ ${2:-} == inference ]]; then\n'))
            subprocess.run(['bash',str(script),str(target),'inference'],check=True)
        rs=t/'shd_train.rs'
        s=change(rs.read_text(),'let mut wall_ms = Vec::new();',
                 'let mut wall_ms = Vec::new();\n    let mut correct=vec![false; test.samples];')
        old='trainer.infer(&[index])?;\n            wall_ms.push(start.elapsed().as_secs_f64() * 1_000.0);'
        s=change(s,old,'let single='+old+'\n            correct[index as usize]=single.accuracy==1.0;')
        s=change(s,'let metrics = trainer.infer(&indices)?;',r'''let metrics = trainer.infer(&indices)?;
    let mut bits=String::new();
    for chunk in correct.chunks(4) {
        let mut val=0;
        for (bit,&c) in chunk.iter().enumerate(){ if c {val|=1<<bit;} }
        bits.push(std::char::from_digit(val,16).unwrap());
    }
    println!("CORRECT,{}",bits);''')
        # A single scalar latency summary is already in benchmark.csv.
        # This experiment only needs the per-clip correctness bitset.
        start=s.index('    let examples = File::options()',s.index('fn measure('))
        s=s[:start]+s[s.index('    let latencies =',start):]
        rs.write_text(s)
        subprocess.run(['bash',str(t/'build_full.sh'),str(target)],check=True)

def run(args):
    # A complete five-factor game. All subsets are chosen before outcomes.
    # An extra unmodified pass resolves the noise floor of that reference.
    masks=list(range(all_on+1))
    if args.masks is not None:masks=args.masks
    random.Random(args.seed).shuffle(masks)
    with tempfile.TemporaryDirectory() as td:
        for order,m in enumerate([all_on]+masks):
            cmd=[str(args.target/'shd_train_full'),'--model','full-adaptive','--seed',str(args.seed),
                '--hidden',str(args.hidden),'--test',str(args.test),'--benchmark-checkpoint',str(args.checkpoint),
                '--benchmark-warmup',str(args.warmup),'--out',td+'/'+str(order)]
            result=subprocess.run(cmd,env=dict(os.environ,SNN_RETAIN=str(m)),text=True,capture_output=True)
            if result.returncode:
                print(result.stderr[-1800:],file=sys.stderr)
                result.check_returncode()
            records=[x for x in result.stderr.splitlines() if x.startswith('FACTORS,')]
            if order==0:
                print('HEADER,order,mask,'+Path(td,str(order),'benchmark.csv').read_text().splitlines()[0]+',single_correct,correct_hex')
                print('FACTOR_HEADER,mask,'+','.join('available_'+v for v in names)+',same_mass,cross_mass,'+','.join('kept_'+v for v in names))
            if not records or len(set(records))!=1:raise ValueError('materialization not uniquely defined')
            print(records[0])
            row=Path(td,str(order),'benchmark.csv').read_text().splitlines()[-1]
            bits=next(x[8:] for x in result.stdout.splitlines() if x.startswith('CORRECT,'))
            print('SHD',order,m,row,sum(int(c,16).bit_count() for c in bits),bits,sep=',',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('target',type=Path)
    p.add_argument('--build',action='store_true')
    p.add_argument('--clock',action='store_true',help='Build a second prepared copy with exact previous-step delivery')
    p.add_argument('--masks',nargs='+',type=int,choices=range(all_on+1))
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--test',type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--hidden',type=int)
    p.add_argument('--warmup',type=int)
    a=p.parse_args()
    if a.build:build(a.target.resolve(),a.clock)
    if a.test:
        if any(x is None for x in (a.checkpoint,a.seed,a.hidden,a.warmup)):p.error('pass all replay arguments')
        run(a)
    elif not a.build:p.error('select --build or --test')

if __name__=='__main__':main()
