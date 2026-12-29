"""Compile a separate one-spike intervention from the clocked diagnostic."""
from build import derive, here, root, sub
from pathlib import Path
import argparse
import concurrent.futures
import os
import subprocess


def generate(out):
    derive(out)
    x=(out/'sync.cu').read_text()
    x=sub(x,'namespace lockstep {','namespace impact {')
    x=sub(x,'lockstep::execute','impact::execute')
    x=sub(x,'sync_fn()','impact_fn()')
    x=sub(x,'    // Keep one mailbox sample','''    auto &diag=*reinterpret_cast<perturb::Tape*>(final_current);
    const size_t stride=size_t(warps)*period*32;
    const size_t pos=size_t(warp)*32+lane;
    static_assert(4*tiles+2*pairs<=64);
    // Keep one mailbox sample''')
    x=sub(x,'        unsigned my_mask[Regions]={};','''        const auto history=diag.hold && tick ? diag.baseline[(tick-1)*stride+pos] : 0ull;
        unsigned my_mask[Regions]={};''')
    x=sub(x,'if (lane==0) frame[first_roi+region]=my_mask[region];','''if (!lane) {
                const unsigned id=first_roi+region;
                unsigned word=my_mask[region];
                diag.publication[size_t(tick)*region_graph::roi_count*period+id]=word;
                if (id==diag.source && tick==diag.generation && word) {
                    word &= word-1;
                    diag.edits=1; // unique writer for this invocation
                }
                frame[id]=word;
            }''')
    x=sub(x,'unpack_half2(spikes[source].b[slot % 2])','''unpack_half2((diag.hold&1) ?
                    perturb::halves(history,4*source+2*(slot%2)) : spikes[source].b[slot % 2])''')
    x=sub(x,'__hfma2(extra_return[g], old_extra[g], dst)','''__hfma2(extra_return[g], (diag.hold&2) ?
                            unpack_half2(perturb::halves(history,4*tiles+2*g)) : old_extra[g], dst)''')
    end=x.index('    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {',
                x.index('spikes[tile].b[p] = pack_half2(fired)'))
    assert x[end-6:end]=='    }\n'
    x=x[:end-6]+'''        perturb::L emitted=0;
        #pragma unroll
        for (int m=0;m<tiles;++m) {
            #pragma unroll
            for (int p=0;p<2;++p) emitted|=perturb::bits(spikes[m].b[p])<<(4*m+2*p);
        }
        #pragma unroll
        for (int g=0;g<pairs;++g) emitted|=perturb::bits(pack_half2(extra_spikes[g]))<<(4*tiles+2*g);
        diag.raster[tick*stride+pos]=emitted;
'''+x[end-6:]
    (out/'impact.cu').write_text('#include "impact_tape.cuh"\n'+x)
    m=(here/'measure.cu').read_text()
    host=m[:m.index('// CPU oracle')]+m[m.index('U natural(const char* arg){'):m.index('string cache(')]
    (out/'run.cu').write_text('#include "impact_tape.cuh"\nextern "C" const void* impact_fn();\n'+
                              host+'#include "impact_run.cuh"\n}\n'+m[m.index('int main(int argc,char** argv)'):])
    

def build(out,arch,shape):
    out.mkdir(parents=True,exist_ok=True)
    generate(out)
    cmd=['nvcc','-O3','-std=c++17','-arch=sm_'+arch,'-I'+str(root),'-I'+str(here),
         '-DHYBRID_REGION_RESIDENT_CTAS='+shape[0],'-DHYBRID_REGION_COMPUTE_WARPS='+shape[1]]
    if shape[2]!='native':
        cmd+=['--maxrregcount='+shape[2]]
    units=[out/'run.cu',out/'sync.cu',out/'impact.cu',root/'region_relay.cu']
    def compile(src):
        obj=out/(src.stem+'.o')
        subprocess.run(cmd+['-c',str(src),'-o',str(obj)],check=True)
        return str(obj)
    with concurrent.futures.ThreadPoolExecutor(min(len(units),len(os.sched_getaffinity(0)))) as pool:
        objs=list(pool.map(compile,units))
    subprocess.run(cmd+objs+['-ldl','-lpthread','-o',str(out/'impact')],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--source-shape',nargs=3,required=True,metavar=('BLOCKS','WARPS','REG_CAP'))
    p.add_argument('--arch')
    args=p.parse_args()
    arch=args.arch or subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],
                                              text=True).splitlines()[0].replace('.','').strip()
    build(args.out.resolve(),arch,args.source_shape)
