"""Extract matched controls from the preserved source. No file in the checkout is edited."""
from pathlib import Path
import argparse, hashlib, os, subprocess, concurrent.futures, time, sys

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
    static_assert(current_bits==10, "membership dilation requires the archived packed fields");
''' + sync[b:]
    # Use the three membership bits directly, with any unused destinations
    # cleared. Dilation places them at 0,10,20 with no overlapping terms.
    for suffix in ('a','b'):
        sync=sub(sync,'route_'+suffix+' & route_multiplier_mask;',
                 '((route_'+suffix+' & 7u) * (1u+(1u<<9)+(1u<<18))) & 0x100401u;')
    a = sync.index('        unsigned my_mask[Regions]')
    b = sync.index('        const auto recurrence',a)
    sync = sync[:a]+'''        unsigned my_mask[Regions]={};
        auto frame=global_boxes+size_t(tick&1)*region_graph::roi_count*period;
        #pragma unroll
        for (int region=0;region<Regions;region++) {
            const int pair=(pairs/Regions)*region;
            my_mask[region]=__ballot_sync(0xffffffffu,
                lane<portal_lanes && (pack_half2(extra_spikes[pair])&0xffffu)!=0);
            if (lane==0) frame[first_roi+region]=my_mask[region];
        }
        join_clock();
        auto fetch = [&](unsigned route) {
            return route ? frame[route>>3] : 0u;
        };
        unsigned raw_a=fetch(route_a),raw_b=SecondRow?fetch(route_b):0u;
''' + sync[b:]
    sync += '''
__global__ void execute(const float* weights, const unsigned* plans, unsigned* boxes,
                        float* voltage, unsigned* spikes, unsigned ticks, int poll,
                        unsigned* counts, unsigned* unused) {
    extern __shared__ __align__(16) unsigned space[];
    const unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/warpSize;
    if (warp>=warps*unsigned(poll)) {
        for (unsigned t=0;t<ticks;++t) join_clock();
        return;
    }
    auto plan=plans+size_t(warp)*plan_stride;
    const bool two=plan[3]==2;
    const unsigned nr=plan[0]&255;
    #define CALL(R,S) update<R,false,S,false>(weights,plan,boxes,voltage,spikes,ticks,poll,counts,space)
    if (nr==1) { if(two){CALL(1,true);} else {CALL(1,false);} }
    else if (nr==2) { if(two){CALL(2,true);} else {CALL(2,false);} }
    else { if(two){CALL(3,true);} else {CALL(3,false);} }
    #undef CALL
}
}
extern "C" const void* sync_fn(){return (const void*)lockstep::execute;}
'''
    (output/'sync.cu').write_text(prefix+sync)

    # Pull uses a source-indexed packet. Push uses destination counters.
    # Internal row IDs may change with a layout; logical ROI IDs do not.
    push = sync.replace('namespace lockstep {','namespace sending {')
    push = push.replace('lockstep::execute','sending::execute').replace('sync_fn()','push_fn()')
    push = sub(push,'    // Keep one mailbox sample', '''    // One 32-bit counter per destination and generation parity.
    // Even with wraparound, modular subtraction is exact because a
    // one generation contributes at most UINT32_MAX.
    unsigned older[Regions]={},last[Regions]={};
    // Keep one mailbox sample''')
    a=push.index('            if (lane==0) frame[first_roi+region]')
    b=push.index('        const auto recurrence',a)
    push=push[:a]+'''            unsigned n=__popc(my_mask[region]);
            if(n){
                unsigned roi=first_roi+region;
                for(size_t e=size_t(final_current[roi])+lane;e<final_current[roi+1];e+=warpSize){
                    unsigned word=final_current[e];
                    atomicAdd(frame+(word&((1u<<plan[2])-1)),n*(1u+(word>>plan[2])));
                }
            }
        }
        join_clock();
''' + push[b:]
    a=push.index('        const unsigned packed_current')
    b=push.index('        __half2 current[Regions]',a)
    push=push[:a]+push[b:]
    push=sub(push,'const unsigned count = (packed_current >> (region * current_bits)) & current_limit;',
        '''const unsigned after=frame[first_roi+region];
            const unsigned count=after-older[region];
            older[region]=last[region];
            last[region]=after;''')
    (output/'push.cu').write_text(prefix+push)


    # One word encodes an ID and the multiplicity minus one. Never use
    # uniqueness of the set of source IDs as a substitute for multiplicity.
    def sparse_reads(src):
        start=src.index('        auto fetch =')
        src=src[:start]+src[src.index('        const auto recurrence',start):]
        start=src.index('        const unsigned packed_current')
        src=src[:start]+src[src.index('        __half2 current[Regions]',start):]
        return sub(src,'const unsigned count = (packed_current >> (region * current_bits)) & current_limit;', '''
            unsigned roi=first_roi+region, sum=0;
            for(size_t pos=size_t(final_current[roi])+lane;pos<final_current[roi+1];pos+=warpSize){
                unsigned word=final_current[pos];
                sum+=(1u+(word>>plan[2]))*__popc(frame[word&((1u<<plan[2])-1)]);
            }
            const unsigned count=__reduce_add_sync(0xffffffffu,sum);''')
    def rename(src,ns,func):
        return src.replace('namespace lockstep {','namespace '+ns+' {').replace(
            'lockstep::execute',ns+'::execute').replace('sync_fn()',func+'_fn()')
    gather = sparse_reads(rename(sync,'gathering','gather'))
    (output/'gather.cu').write_text(prefix+gather)

    # A rank owns a contiguous run of complete logical warps. Local slab
    # and output addresses stay relative to this run. Packet IDs are global.
    def distributed(base,oldns,fn):
        src=base.replace('namespace '+oldns+' {','namespace '+fn+' {')
        src=src.replace(oldns+'::execute',fn+'::execute').replace(
            ('sync' if oldns=='lockstep' else 'gather')+'_fn()',fn+'_fn()')
        a=src.index('__device__ __noinline__ void join_clock')
        src=src[:a]+src[src.index('template<int Regions, bool Trace',a):]
        src=sub(src,'        auto frame=global_boxes+size_t(tick&1)*region_graph::roi_count*period;',
            '''        const Wire* wire=reinterpret_cast<const Wire*>(final_current);
        const unsigned phase=(tick&1)*wire->count;''')
        src=sub(src,'if (lane==0) frame[first_roi+region]=my_mask[region];',
            'if (!lane) snn_peer::post(wire,global_boxes,phase,first_roi+region,my_mask[region]);')
        src=sub(src,'        join_clock();',
            '        if(!snn_peer::exchange(wire,unsigned(period)+tick+1u))return;')
        if oldns=='lockstep':
            src=sub(src,'!Relay && period == 0 ? 0 : __reduce_add_sync','__reduce_add_sync')
            src=sub(src,'return route ? frame[route>>3] : 0u;',
                        'return route ? wire->input[route>>3][phase] : 0u;')
        else:
            src=src.replace('final_current[roi','wire->csr[roi')
            src=sub(src,'unsigned word=final_current[pos];','unsigned word=wire->csr[pos];')
            src=sub(src,'__popc(frame[word&((1u<<plan[2])-1)])',
                        '__popc(wire->input[word&((1u<<plan[2])-1)][phase])')
        src=sub(src,'if (warp>=warps*unsigned(poll)) {',
            '''auto control=reinterpret_cast<const Wire*>(counts);
    if (warp>=control->localWarps) {''')
        src=sub(src,'for (unsigned t=0;t<ticks;++t) join_clock();',
            'for (unsigned t=0;t<ticks;++t)if(!snn_peer::exchange(control,unsigned(poll)+t+1u))return;')
        return src
    code=distributed(sync,'lockstep','mesh')+distributed(gather,'gathering','meshpull')
    # The two extractions include definitions private to their own namespaces.
    (output/'mesh.cu').write_text(prefix+'#define SNN_PEER_KERNEL 1\n#include "wire.cuh"\n'+code)

    # Matched arithmetic control. Exchange A and B elements with shuffles
    # and accumulate the same two columns with CUDA half2 operations.
    # Equivalence relies on the dyadic generator and its partial-sum bound.
    scalar = rename(sync,'scalar_ops','lanes')
    scalar=sub(scalar,'            add_half_synapses(drive, w, source);','''            __half2 d[2]={unpack_half2(drive.b[0]),unpack_half2(drive.b[1])};
            #pragma unroll
            for (int j=0;j<8;j++){
                unsigned c=(lane%4)*2;
                unsigned z=j%4;
                auto x=unpack_half2(__shfl_sync(~0u,source.b[j/4],4*c+z));
                auto y=unpack_half2(__shfl_sync(~0u,source.b[j/4],4*(c+1)+z));
                auto lo=__lows2half2(x,y),hi=__highs2half2(x,y);
                #pragma unroll
                for(int p=0;p<2;p++){
                    auto a=unpack_half2(__shfl_sync(~0u,w.a[2*(j/4)+p],4*(lane/4)+z));
                    d[p]=__hfma2(__low2half2(a),lo,d[p]);
                    d[p]=__hfma2(__high2half2(a),hi,d[p]);
                }
            }
            drive.b[0]=pack_half2(d[0]);
            drive.b[1]=pack_half2(d[1]);''')
    (output/'lanes.cu').write_text(prefix+scalar)

    # Compare loading biases from shared memory to requesting all weights
    # and biases as per-thread values. The compiler may spill either version.
    registers = rename(sync,'independent_bias','regs')
    (output/'regs.cu').write_text(prefix.replace('SHARED_TENSOR_BIAS 1','SHARED_TENSOR_BIAS 0')+registers)

    # Out-of-core relative to SM storage only. The whole state still fits
    # on the device. In-place private state is safe because only packets
    # (in two disjoint global frames) cross the boundary of a warp.
    paged=sync.replace('namespace lockstep {','namespace paged {')
    paged=paged.replace('lockstep::execute','paged::execute').replace('sync_fn()','paged_fn()')
    a=paged.index('    // Keep one mailbox sample')
    b=paged.index('        unsigned my_mask[Regions]',a)
    paged=paged[:a]+'''    const unsigned step=ticks;
    if(step){
        #pragma unroll
        for(int m=0;m<tiles;++m) {
            #pragma unroll
            for(int p=0;p<2;++p) {
                auto i=size_t(warp)*cells+m*128+p*64+lane;
                voltage[m][p]=__floats2half2_rn(out_v[i],out_v[i+32]);
                spikes[m].b[p]=pack_half2(__floats2half2_rn(out_spikes[i],out_spikes[i+32]));
            }
        }
        #pragma unroll
        for(int g=0;g<pairs;++g) {
            auto i=size_t(warp)*cells+tensor_cells+g*64+lane;
            extra_v[g]=__floats2half2_rn(out_v[i],out_v[i+32]);
            extra_spikes[g]=__floats2half2_rn(out_spikes[i],out_spikes[i+32]);
        }
    }
    {
        const unsigned tick=step;
        unsigned my_mask[Regions]={};
        if constexpr(clique) {
            #pragma unroll
            for(int r=0;r<Regions;++r)
                my_mask[r]=__ballot_sync(0xffffffffu, lane<portal_lanes &&
                    (pack_half2(extra_spikes[(pairs/Regions)*r])&0xffffu)!=0);
        }
        auto frame=global_boxes+size_t(step&1)*region_graph::roi_count*period;
''' + paged[paged.index('        auto fetch =',b):]
    # The generated current trace is disabled for this path.
    pos=paged.index('    #pragma unroll\n    for (int m = 0; m < tiles; ++m) {',paged.index('spikes[tile].b[p] = pack_half2(fired)'))
    paged=paged[:pos]+'''    #pragma unroll
    for (int region=0;region<Regions;region++) {
        const int pair=(pairs/Regions)*region;
        unsigned word=__ballot_sync(0xffffffffu,
            lane<portal_lanes && (pack_half2(extra_spikes[pair])&0xffffu)!=0);
        if(!lane) global_boxes[size_t((step+1u)&1u)*region_graph::roi_count*period+first_roi+region]=word;
    }
''' + paged[pos:]
    paged=sub(paged,'        for (unsigned t=0;t<ticks;++t) join_clock();','')
    a=paged.index('__device__ __noinline__ void join_clock')
    paged=paged[:a]+paged[paged.index('template<int Regions, bool Trace',a):]
    (output/'paged.cu').write_text(prefix+sparse_reads(paged))

def phase_source(out):
    # The counter-only tracer remains available. Arrange for a second
    # implementation that changes diagnostics only, including its ABI.
    s=(out/'stamp.cu').read_text()
    s=sub(s,'namespace stamped {','namespace phase_measured {')
    start=s.index('struct Stats {')
    stop=s.index('Stats a={}, b={};',start)
    s='#include "phase.cuh"\n'+s[:start]+'using Stats = relay_timing::Moment;\n    '+s[stop:]
    s=sub(s,'a.add(raw_a);','a.add(raw_a,tick);')
    s=sub(s,'b.add(raw_b);','b.add(raw_b,tick);')
    s=sub(s,'sizeof(Stats)==7*sizeof(unsigned)','sizeof(Stats)==sizeof(relay_timing::Moment)')
    s=sub(s,'7*warps*64+first_roi+r','(sizeof(Stats)/sizeof(unsigned))*warps*64+first_roi+r')
    s=sub(s,'stamp_fn()', 'phase_fn()')
    s=sub(s,'stamped::kernel<false,true>', 'phase_measured::kernel<false,true>')
    (out/'phase.cu').write_text(s)

def build(out,arch,definitions,phase=False):
    out.mkdir(parents=True,exist_ok=True)
    derive(out)
    flags=['nvcc','-O3','-std=c++17','-lineinfo','-arch=sm_'+arch,'-I'+str(root),'-I'+str(here),
           '-Xptxas=-v',
           '-DHYBRID_REGION_RESIDENT_CTAS='+definitions[0],'-DHYBRID_REGION_COMPUTE_WARPS='+definitions[1]]
    if definitions[2]!='native':flags+=['--maxrregcount='+definitions[2]]
    units=[here/'measure.cu',root/'region_relay.cu',out/'stamp.cu',out/'sync.cu',out/'lift.cu',out/'push.cu',out/'paged.cu',out/'gather.cu',out/'lanes.cu',out/'regs.cu',out/'mesh.cu']
    if phase:
        phase_source(out)
        flags+=['-DSTUDY_PHASE=1']
        units.append(out/'phase.cu')
    # Bind reusable timing evidence to the actual sources and compiler.
    digest=hashlib.sha256()
    digest.update(subprocess.check_output(['nvcc','--version']))
    digest.update(repr([arch,definitions]).encode())
    for path in sorted(units+list(root.glob('*.cuh'))+list(root.glob('*.hpp'))+
                       list(here.glob('*.hpp'))+list(here.glob('*.cuh'))+[root/'region_snn.cu',here/'build.py']):
        body=path.read_bytes()
        digest.update(path.name.encode()+b'\0'+len(body).to_bytes(8,'little')+body)
    flags+=['-DSTUDY_BUILD_ID=build_'+digest.hexdigest()]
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
    subprocess.run(flags+objs+['-ldl','-lpthread','-o',str(out/'measure')],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--arch',help='nvcc target, normally detected on the execution device')
    parser.add_argument('--source-shape',nargs=3,metavar=('BLOCKS','WARPS','REG_CAP'),required=True,help='historical build input, independent of the target name')
    parser.add_argument('--with-phase',action='store_true',help='also build the separate mailbox time diagnostic')
    args=parser.parse_args()
    arch=args.arch or subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],text=True).splitlines()[0].replace('.','').strip()
    start=time.monotonic()
    build(args.out.resolve(),arch,args.source_shape,args.with_phase)
    print('BUILD_SECONDS',time.monotonic()-start,flush=True)
