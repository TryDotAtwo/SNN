"""Run a GeNN 5.4.0 event-driven comparison on the exported graph.

Use the same GPU as the clocked run. This implementation uses GeNN sparse
StaticPulse populations for local synapses and a GeNN custom update for the
shared regional current. The input is a simulator fixture, not a checkpoint.
"""
import ctypes as C
import sys, time, os
import numpy as np
from pygenn import (GeNNModel, VarAccess, ParallelismHint, create_neuron_model, create_custom_update_model,
                    create_egp_ref, create_var_ref, init_postsynaptic, init_weight_update)

def rounded(instruction, value):
    # Round normal and subnormal numbers to a binary16 grid with ties to even.
    # The generated model stays far from overflow. GeNN variables store the
    # rounded numbers as floats; conversion cost is part of this implementation.
    return f"""{{
        double z = (double)({value});
        int power = 10 - ilogb(fmax(fabs(z), 0.00006103515625d));
        {instruction} = (float)ldexp(rint(ldexp(z, power)), -power);
    }}"""

def read(path):
    with open(path,'rb') as f:
        def u(n):return np.fromfile(f,dtype='<u4',count=n)
        def x(n):return np.fromfile(f,dtype='<f4',count=n)
        fmt,N,R,M,P,T,W,L,S=map(int,u(9))
        assert fmt==1
        leak,gain=map(float,x(2))
        regions,ports,offsets,sources,bias=u(N),u(N),u(R+1),u(M),x(N)
        syn=[]
        for _ in range(2):
            n=int(u(1)[0])
            syn.append((u(n),u(n),x(n)))
        ref_v=x(N);ref_s=u(N)
        assert not f.read(1) and len(ref_s)==N
    return (N,R,M,P,T,W,L,S,leak,gain,regions,ports,offsets,sources,bias,syn,ref_v,ref_s)

def native_rounding(model):
    """Lower only casts and multiply-adds on the binary16 grid in GeNN output.

    PyGeNN 5.4.0 does not expose a half scalar in the snippet dialect.
    Compile a separate model to keep the unmodified GeNN baseline reusable.
    No change to the spike handler, launch layout, graph or update order.
    """
    import re, subprocess
    from pathlib import Path
    directory=Path(model.name+'_CODE')
    source=directory/'neuronUpdate.cc'
    text=source.read_text()
    pattern=(r'double _z = \(double\)\(([^;\n]+)\);\s+'
             r'int32_t _power = 10 - ilogb\(fmax\(fabs\(_z\), 0\.00006103515625\)\);\s+'
             r'(\w+) = \(float\)ldexp\(rint\(ldexp\(_z, _power\)\), -_power\);')
    def lower(m):
        exp,dest=m.groups()
        if dest=='_lV':
            mm=re.fullmatch(r'\(double\)_lV \* ([0-9.e+-]+) \+ \(double\)_drive',exp)
            if not mm:raise RuntimeError('unexpected generated voltage expression')
            args=','.join('__float2half_rn('+s+')' for s in ('_lV',mm[1]+'f','_drive'))
            return '_lV = __half2float(__hfma('+args+'));'
        if dest!='_drive':raise RuntimeError(dest)
        return dest+' = __half2float(__float2half_rn('+exp+'));'
    out,substitutions=re.subn(pattern,lower,text)
    if substitutions!=5 or '_power' in out:raise RuntimeError('unexpected GeNN rounding')
    source.write_text('#include <cuda_fp16.h>\n'+out)
    subprocess.run(['make','-C',str(directory)],check=True)
    print('GENN_CASTS',substitutions,flush=True)

def main():
    t0=time.perf_counter()
    N,R,M,P,T,W,L,S,leak,gain,regions,ports,offsets,sources,bias,syn,ref_v,ref_s=read(sys.argv[1])
    print('GENN_MODEL',N,R,M,P,T,W,L,S,sum(len(e[0]) for e in syn),flush=True)
    native=bool(int(os.environ.get('GENN_NATIVE','0')))
    model=GeNNModel('float','NativeComparator' if native else 'ResidentComparator',backend='cuda')
    model.dt=1.0
    hint=os.environ.get("GENN_HINT","pre")
    assert hint in ("pre","post")
    profile=bool(int(os.environ.get("GENN_PROFILE","0")))
    model.timing_enabled=profile
    # Each Tensor drive is an exact sum on the 1/64 grid. CUDA groups use
    # two ordered partials, which can round differently near threshold.
    f_body=f"""
    float drive = 0.0f;
    if ((id % {W}) < {T}) {{
        {rounded('drive','bias + Isyn + regional[area]')}
    }}
    else {{
        {rounded('drive','bias + regional[area]')}
        {rounded('drive','drive + Isyn')}
        {rounded('drive','drive + aux')}
    }}
    {rounded('V',f'(double)V * {leak}d + (double)drive')}
    fired = V >= 1.0f ? 1.0f : 0.0f;
    if (port < {R*P}) {{
        outgoing[port] = fired;
    }}
    """
    extra=[('outgoing','float*'),('regional','float*'),('offsets','unsigned int*'),('senders','unsigned int*')]
    lif=create_neuron_model('ResidentLIF',
        vars=[('V','scalar'),('fired','scalar'),('bias','scalar',VarAccess.READ_ONLY),
              ('area','unsigned int',VarAccess.READ_ONLY),('port','unsigned int',VarAccess.READ_ONLY)],
        extra_global_params=extra,additional_input_vars=[('aux','scalar',0.0)],
        sim_code=f_body,threshold_condition_code='fired > 0.0f',reset_code='V = 0.0f;',
        auto_refractory_required=False)
    pop=model.add_neuron_population('Cells',N,lif,{},dict(V=0.0,fired=0.0,bias=bias,area=regions,port=ports))
    for (n,_),x in zip(extra,[np.zeros(R*P,dtype=np.float32),np.zeros(R,dtype=np.float32),offsets,sources]):
        pop.extra_global_params[n].set_init_values(x)
    # The referencing population fixes the custom update's iteration domain.
    # Only the first R ids perform the reduction. No extra neuron is counted.
    reducer=create_custom_update_model('PortCount',var_refs=[('domain','scalar')],
        extra_global_param_refs=extra,update_code=f"""
        if (id < {R}) {{
            float count = 0.0f;
            for (unsigned int e = offsets[id]; e < offsets[id + 1]; e++) {{
                unsigned int base = senders[e] * {P};
                for (unsigned int j = 0; j < {P}; j++) {{
                    count += outgoing[base + j];
                }}
            }}
            regional[id] = count * {gain}f;
        }}
        """)
    model.add_custom_update('PortLookup','Lookup',reducer,{}, {},
        {'domain':create_var_ref(pop,'V')},{name:create_egp_ref(pop,name) for name,_ in extra})
    for name,(src,dst,weight) in zip(('Local','Second'),syn):
        a=model.add_synapse_population(name,'SPARSE',pop,pop,
            init_weight_update('StaticPulse',{},dict(g=weight)),init_postsynaptic('DeltaCurr'))
        if name=='Second':a.post_target_var='aux'
        a.set_sparse_connections(src,dst)
        degree=int(np.bincount(src).max())
        if hint=="pre":
            a.parallelism_hint=ParallelismHint.PRESYNAPTIC
            # More than the largest row would leave entire threads idle.
            requested=os.environ.get("GENN_THREADS","1")
            a.num_threads_per_spike=(degree if requested=="row" else min(degree,int(requested)))
        print("GENN_LAYOUT",name,hint,degree,a.num_threads_per_spike,flush=True)
    t1=time.perf_counter()
    model.build(always_rebuild=native)
    if native:native_rounding(model)
    t2=time.perf_counter()
    model.load()
    print('GENN_SETUP',t1-t0,t2-t1,time.perf_counter()-t2,flush=True)
    rt=C.CDLL('libcudart.so')
    def cuda(fn,*args):
        code=getattr(rt,fn)(*args)
        if code:raise RuntimeError((fn,code))
    start,end=C.c_void_p(),C.c_void_p()
    for event in (start,end):cuda('cudaEventCreate',C.byref(event))
    def iteration():
        cuda('cudaDeviceSynchronize')
        begin=time.perf_counter()
        cuda('cudaEventRecord',start,None)
        for _ in range(L):
            model.custom_update('Lookup')
            model.step_time()
        cuda('cudaEventRecord',end,None)
        cuda('cudaDeviceSynchronize')
        wall=1e6*(time.perf_counter()-begin)
        elapsed=C.c_float()
        cuda('cudaEventElapsedTime',C.byref(elapsed),start,end)
        return elapsed.value*1.e3,wall
    # Same initialization, one complete trace per timing. Reloading resets
    # state and sparse input queues outside the measured interval.
    values=[]
    for j in range(int(sys.argv[2])):
        if j:
            model.unload()
            model.load()
        device,wall=iteration()
        if profile:
            print("GENN_PHASES",j,model.neuron_update_time,model.presynaptic_update_time,model.get_custom_update_time('Lookup'),flush=True)
        for field in ('V','fired'):pop.vars[field].pull_from_device()
        v=pop.vars['V'].view.reshape(-1)
        s=pop.vars['fired'].view.reshape(-1)
        diffs=(np.count_nonzero(ref_s!=s),np.count_nonzero(ref_v!=v))
        print('GENN_TRACE',j,L,device,wall,int(s.sum()),int(ref_s.sum()),*diffs,
              float(np.max(np.abs(v-ref_v))),flush=True)
        if any(diffs):
            idx=np.flatnonzero((s!=ref_s)|(v!=ref_v))
            for i in idx[:2]:print('FIRST_DIFF',int(i),v[i],ref_v[i],s[i],ref_s[i])
            raise RuntimeError("state mismatch: timings cannot be used as matched")
        values.append((device,wall))
    d,w=np.median(np.array(values),axis=0)
    print('GENN_RESULT',S,L,len(values),N,d,w,N*L/d*1.e-6,flush=True)

if __name__=='__main__':main()
