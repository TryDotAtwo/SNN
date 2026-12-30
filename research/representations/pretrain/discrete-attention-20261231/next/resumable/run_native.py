"""Independent native checkpoint integration. No WikiText, bAbI, user files or GPU. To run:
python run_native.py /tmp/chunk.so; import the generic one-probe planner as portfolio.
"""
import ctypes as ct,hashlib,json,os,sys,time
from itertools import product
from portfolio import plan

def debruijn(k):
    """Order-two cyclic cover of all ordered symbol pairs; equal horizon for both workloads."""
    out=[]
    for i in range(k):
        out.append(i)
        for j in range(i+1,k):out.extend([i,j])
    assert len(out)==k*k
    assert len(set(zip(out,out[1:]+out[:1])))==k*k
    return bytes(out)
def work(k,variant):
    axis=debruijn(k); seq=(axis*((256*256)//len(axis)))
    if variant:
        seq=seq[::-1];offset=variant%len(seq);seq=seq[offset:]+seq[:offset]
    return seq+seq[:1]
def make(libname):
    so=ct.CDLL(libname);f=so.chunk_eval
    f.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_size_t,ct.c_size_t,ct.c_int,ct.POINTER(ct.c_int),
                ct.c_int,ct.c_int,ct.POINTER(ct.c_int64)];f.restype=ct.c_int
    mapping=(ct.c_int*256)(*([0]*256))
    def score(x,m):
        begin=time.perf_counter_ns()
        raw=(ct.c_ubyte*len(x)).from_buffer_copy(x);result=(ct.c_int64*257)()
        if f(raw,len(x),256,0,mapping,1,m,result):raise RuntimeError('native scorer')
        out=list(result)
        return time.perf_counter_ns()-begin,out
    return score
def main():
    begin=time.perf_counter_ns();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    score=make(sys.argv[1]); start=time.perf_counter_ns()
    sizes=(2,256);cal=[];cal_service=0;calbytes=0
    for rep,arm_order in enumerate(((0,1,2),(2,1,0))):
        profile={}
        for k in sizes:
            x=work(k,0);profile[k]=[0,0,0];ref=None
            for a in arm_order:
                dur,out=score(x,a);cal_service+=dur;calbytes+=len(x)-1
                profile[k][a]=dur
                if ref is None:ref=out
                assert ref==out
        cal.append(profile)
    cal_elapsed=time.perf_counter_ns()-start
    # Shapes are part of the acquired input; no withholding known side information.
    # As well as three constants include the legitimate strongest shape-dependent fixed expert.
    sizes=(2,256,256,2);xs=[work(k,j+1) for j,k in enumerate(sizes)]
    shape={k:min(range(3),key=lambda a:max(prof[k][a] for prof in cal)) for k in set(sizes)}
    physical=lambda e,k:shape[k] if e==3 else e
    tapes=[[[prof[k][physical(e,k)] for e in range(4)] for k in sizes] for prof in cal]
    # All backends accept canonical buffers. No backend-specific persistent layout conversion
    # or cancellation exists in this implementation; each native call includes fresh setup.
    p0=time.perf_counter_ns();p=plan(tapes,0,2)
    plan_ns=time.perf_counter_ns()-p0
    certified=False # observed wall-clock samples are NOT hard future upper bounds
    # Strong fallback for uncovered timing is robust fixed expert over supplied calibration traces.
    fixed=min(range(4),key=lambda e:(max(sum(row[e] for row in t) for t in tapes),e!=2,e))
    version=hashlib.sha256(b'reset256/d0/route-all0/sortedbytes/v1'+b''.join(
        hashlib.sha256(x).digest() for x in xs)).hexdigest()
    def initial():return dict(version=version,at=0,spent_targets=0,total=[0]*257,log=[],expert=p['first'],
                              ood=False,checkpoint_ns=0)
    def advance(s,cap):
        if s['version']!=version or cap<s['spent_targets']:raise ValueError('bad resume')
        while s['at']<len(xs):
            j=s['at'];x=xs[j];n=len(x)-1
            if s['spent_targets']+n>cap:break
            e=s['expert'];a=physical(e,sizes[j]);dur,v=score(x,a)
            s['log'].append(dict(window_id=j,backend=a,expert=e,ns=dur))
            s['total']=[i+h for i,h in zip(s['total'],v)]
            s['spent_targets']+=n;s['at']+=1
            if j==0 and p['kind']=='probe':
                if dur in p['follow']:s['expert']=p['follow'][dur]
                else:s['expert']=fixed;s['ood']=True
    sn=initial();cap=sum(len(x)-1 for x in xs);t=time.perf_counter_ns()
    advance(sn,cap//2);assert sn['at']==2 and sn['spent_targets']==cap//2
    c0=time.perf_counter_ns();sn=json.loads(json.dumps(sn));sn['checkpoint_ns']=time.perf_counter_ns()-c0
    advance(sn,cap);adaptive_elapsed=time.perf_counter_ns()-t
    assert [a['window_id'] for a in sn['log']]==list(range(4))
    # Independent matched offline tests; all their work is reported, not charged as productive
    # toward the native adaptive pass. Nothing about their times changes the checkpoint.
    reference=[]
    for expert in range(4):
        t=time.perf_counter_ns();tot=[0]*257
        for j,x in enumerate(xs):
            dur,v=score(x,physical(expert,sizes[j]))
            tot=[i+h for i,h in zip(tot,v)]
        reference.append(time.perf_counter_ns()-t);assert tot==sn['total']
    print(json.dumps(dict(clock_model_certified=certified,work_units_in_hard_budget='returned byte targets',
        native_model='same canonical number of targets, default zero, 256-byte reset, collapsed routing',
        train_shape_timing_ns=cal,calibration_targets=calbytes,calibration_service_ns=cal_service,
        calibration_wall_ns=cal_elapsed,shape_expert=shape,policy=p,planning_ns=plan_ns,
        out_of_model_fallback=sn['ood'],run_log=sn['log'],checkpoint_serialization_ns=sn['checkpoint_ns'],
        total_returned_targets=sn['spent_targets'],native_service_ns=sum(a['ns'] for a in sn['log']),
        adaptive_wall_ns=adaptive_elapsed,fixed_expert_comparison_wall_ns=reference,
        conditioning_and_audit_whole_script_ns=time.perf_counter_ns()-begin,
        baseline_correct=sn['total'][0],best_gain=max(sn['total'][1:]),
        sum_vector_sha=hashlib.sha256(repr(sn['total']).encode()).hexdigest()),indent=2))
if __name__=='__main__':main()
