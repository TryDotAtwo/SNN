"""Extract matched controls from the preserved source. No file in the checkout is edited."""
from pathlib import Path
import argparse, os, subprocess, concurrent.futures, time, sys

here = Path(__file__).resolve().parent
root = here.parents[1]

def sub(x, a, b):
    if x.count(a) != 1:
        raise ValueError(f'expected one occurrence of {a!r}')
    return x.replace(a, b)

def derive(output):
    header = (root/'region_snn_device.cuh').read_text()
    relay = (root/'region_relay_device.cuh').read_text()
    # Derive the build from the input shape. Override the original historical
    # schedule only in explicitly named controls.
    prefix = '''#define HYBRID_REGION_RELAY_FORWARD_OUTPUT 1
#define HYBRID_REGION_SHARED_TENSOR_BIAS 1
#define HYBRID_REGION_SHARED_TENSOR_WORDS 0
#define HYBRID_REGION_SHARED_EDGE_WORDS 0
#include <cooperative_groups.h>
'''
    original = (root/'region_relay.cu').read_text().split('#include "region_snn_device.cuh"')[0]
    sig = 'namespace region_snn {'
    def isolate(code,ns):
        return sub(code,sig,'namespace '+ns+' { using namespace region_snn;')

    # The measured baseline and the original relay linkage are untouched.
    # Stamp t is the generation of the prior spikes, with 0 the initial silence.
    src = isolate(header, 'stamped')
    src = sub(src, 'ring_store(addr, my_mask[region]);',
              'ring_store(addr, (tick << 5) | __popc(my_mask[region]));')
    src = sub(src, '// Keep one mailbox sample', '''struct Stats {
        unsigned last, fresh, held, empty, regress, distinct_spikes, used_spikes;
        __device__ __forceinline__ void add(unsigned x) {
            unsigned id = x >> 5, n = x & 31u;
            empty += id == 0;
            fresh += id > last;
            held += (id == last) && id;
            regress += id < last;
            distinct_spikes += (id > last) ? n : 0;
            used_spikes += n;
            last = id;
        }
    };
    Stats a={}, b={};
    unsigned sent[Regions]={};
    // Keep one mailbox sample''')
    src = sub(src,'const auto recurrence =', '''a.add(raw_a);
        if constexpr (SecondRow) b.add(raw_b);
        #pragma unroll
        for (int r=0; r<Regions; ++r) sent[r]+=__popc(my_mask[r]);
        const auto recurrence =''')
    src = src.replace('__popc(raw_a)','(raw_a & 31u)').replace('__popc(raw_b)','(raw_b & 31u)')
    pos = src.index('    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {', src.index('spikes[tile].b[p] = pack_half2(fired)'))
    src = src[:pos]+'''    static_assert(sizeof(Stats)==7*sizeof(unsigned));
    auto history=reinterpret_cast<Stats*>(final_current);
    history[warp*64+lane]=a;
    if constexpr (SecondRow) history[warp*64+32+lane]=b;
    if (!lane)
        for (int r=0;r<Regions;r++) final_current[7*warps*64+first_roi+r]=sent[r];
''' + src[pos:]
    # No unrolling of the tracing loop: the extra state must not displace a CTA.
    (output/'stamp.cu').write_text(prefix + '#define HYBRID_REGION_TICK_UNROLL 1\n'+src+
        '\nextern "C" const void* stamp_fn(){return (const void*)stamped::kernel<false,true>;}\n')

    # A connected cover. Host-generated source IDs address the absolute sender.
    # Locally the receiving warp still indexes a base ROI. All targets in a CTA
    # fold the same source pair, so a single mirror remains sufficient.
    lift = relay.replace('namespace region_snn {','namespace lifted {')
    lift = sub(lift,'publish(mirrors, sources[row], masks[row]);',
          'publish(mirrors, sources[row] == empty_source ? empty_source : sources[row] % region_graph::roi_count, masks[row]);')
    src = sub(header,'#include "region_relay_device.cuh"','').replace(sig,'namespace lifted {')
    src = sub(src,'const uint32_t* plan = plans + size_t(warp) * plan_stride;', '''const unsigned copy=blockIdx.x/blocks, owner=blockIdx.x%blocks;
    const uint32_t* plan=plans+size_t(warp%warps)*plan_stride;''')
    src = sub(src,'plans[blockIdx.x * block_warps * plan_stride + 2]', 'plans[owner * block_warps * plan_stride + 2]')
    src = sub(src,'blockIdx.x + 1 == blocks','owner + 1 == blocks')
    src = sub(src,'plans[(blockIdx.x + 1) * block_warps * plan_stride + 2]', 'plans[(owner + 1) * block_warps * plan_stride + 2]')
    src = sub(src,'mailboxes, first, count);','mailboxes, first + copy*region_graph::roi_count, count);')
    src = sub(src,'final_current[first_roi + region]',
        'final_current[(blockIdx.x/blocks)*region_graph::roi_count + first_roi + region]')
    (output/'lift.cu').write_text(original+'\n'+lift+'\n'+src+
        '\nextern "C" const void* lift_fn(){return (const void*)lifted::kernel<false,true>;}\n'
        'extern "C" const void* marker_fn(){return (const void*)lifted::kernel<true,true>;}\n')

    # Two alternating global frames. Publication t reads only spikes t-1.
    # The grid barrier of t+1 makes reusing the t frame at t+2 safe.
    # One vertex per lane/slot, no padding inside any counted neuron tile.
    sync = isolate(header.split('template<bool Trace, bool Relay = false>')[0], 'lockstep')
    a = sync.index('template<int Regions, bool Trace')
    sync=sync[:a]+'''__device__ __noinline__ void join_clock() {
    cooperative_groups::this_grid().sync();
}
''' + sync[a:]
    a = sync.index('    const unsigned warp = Relay')
    b = sync.index('    const float* slab',a)
    sync=sync[:a]+'''    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    const unsigned block_threads = blockDim.x;
''' + sync[b:]
    a = sync.index('        unsigned my_mask[Regions]')
    b = sync.index('        const auto recurrence',a)
    sync = sync[:a]+'''        unsigned my_mask[Regions]={};
        auto frame=global_boxes+size_t(tick&1)*region_graph::roi_count;
        #pragma unroll
        for (int region=0;region<Regions;region++) {
            const int pair=(pairs/Regions)*region;
            my_mask[region]=__ballot_sync(0xffffffffu,
                lane<portal_lanes && (pack_half2(extra_spikes[pair])&0xffffu)!=0);
            if (lane==0) frame[first_roi+region]=my_mask[region];
        }
        join_clock();
        auto fetch = [&](unsigned route) {
            unsigned slot=(route>>route_slot_shift)&route_slot_limit;
            return route ? frame[slot+((route&remote_flag)?0:plan[2])] : 0u;
        };
        unsigned raw_a=fetch(route_a),raw_b=SecondRow?fetch(route_b):0u;
''' + sync[b:]
    sync += '''
__global__ void execute(const float* weights, const unsigned* plans, unsigned* boxes,
                        float* voltage, unsigned* spikes, unsigned ticks, int poll,
                        unsigned* counts, unsigned* unused) {
    extern __shared__ __align__(16) unsigned space[];
    const unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/warpSize;
    if (warp>=warps) {
        for (unsigned t=0;t<ticks;++t) join_clock();
        return;
    }
    auto plan=plans+size_t(warp)*plan_stride;
    const bool two=plan[3]==2;
    const unsigned nr=plan[0]&255;
    #define CALL(R,S) update<R,false,S,false>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,space)
    if (nr==1) {CALL(1,false);}
    else if (nr==2) { if(two){CALL(2,true);} else {CALL(2,false);} }
    else { if(two){CALL(3,true);} else {CALL(3,false);} }
    #undef CALL
}
}
extern "C" const void* sync_fn(){return (const void*)lockstep::execute;}
'''
    (output/'sync.cu').write_text(prefix+sync)

def build(out,arch,definitions):
    out.mkdir(parents=True,exist_ok=True)
    derive(out)
    flags=['nvcc','-O3','-std=c++17','-lineinfo','-arch=sm_'+arch,'-I'+str(root),
           '-Xptxas=-v','--maxrregcount='+definitions[2],
           '-DHYBRID_REGION_RESIDENT_CTAS='+definitions[0],'-DHYBRID_REGION_COMPUTE_WARPS='+definitions[1]]
    units=[here/'measure.cu',root/'region_relay.cu',out/'stamp.cu',out/'sync.cu',out/'lift.cu']
    def compile(src):
        target=out/(src.stem+'.o')
        cmd=flags+['-c',str(src),'-o',str(target)]
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/(src.stem+'.build.log')).write_text(p.stdout)
        if p.returncode:
            print(src.name,p.stdout[-3500:],file=sys.stderr)
            raise RuntimeError(src.name)
        return str(target)
    # One compiler per available CPU, limited also by the number of units.
    with concurrent.futures.ThreadPoolExecutor(min(len(units),len(os.sched_getaffinity(0)))) as pool:
        objs=list(pool.map(compile,units))
    subprocess.run(flags+objs+['-o',str(out/'measure')],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--arch',help='nvcc target, normally detected on the execution device')
    parser.add_argument('--source-shape',nargs=3,metavar=('BLOCKS','WARPS','REG_CAP'),required=True,help='historical build input, independent of the target name')
    args=parser.parse_args()
    arch=args.arch or subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],text=True).splitlines()[0].replace('.','').strip()
    start=time.monotonic()
    build(args.out.resolve(),arch,args.source_shape)
    print('BUILD_SECONDS',time.monotonic()-start,flush=True)
