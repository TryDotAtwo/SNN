"""Reproduce staged RF1 FIT study. stdout JSON; no dataset writes.

Usage:
 python run.py WORKSPACE OH2.hex seed
 python run.py WORKSPACE OH2.hex palette SEED_RESULT.json
 python run.py WORKSPACE OH2.hex uniform PALETTE_RESULT.json
All pinned input verification occurs in Old.load; previous results are local
FIT-only selected witnesses, no heldout/checkpoint tuning.
"""
from pathlib import Path
import sys,json,time,hashlib,resource
import pretrain_native_record_key_fit_20261231 as Old
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_fresh_fit_20261231 as F
import pretrain_native_record_fresh_edit_20261231 as E
import pretrain_native_record_fresh_palette_20261231 as P
import pretrain_native_record_fresh_uniform_20261231 as U
import pretrain_native_record_fresh_verify_20261231 as V

def run(path,head,stage,prior=None):
    t=time.perf_counter()
    D,_,_,g,base=Old.load(path)
    assert hashlib.sha256(head).hexdigest()=='83c8b20b5aec81be54c0eca107c5b852731d9f43d6dd823d139a1843885f2f35'
    assert hashlib.sha256(base).hexdigest()=='12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b'
    A=X.Arithmetic(X.initial_precision(sum(map(len,D))))
    z=dict(load_seconds=time.perf_counter()-t,p=A.p,base_bytes=len(base))
    M,prep,W=F.prepare(D,g,head,A,return_wb=True);z['prepare']=prep
    if stage=='seed':
        arms,C,stat=F.fit(A,head,M);z['fit']=stat
        z['initial']={k:F.summary(A,head,arm) for k,arm in arms.items()}
        arms,ex=E.refine(A,head,M,arms,C);z['refine']=ex
        z['incumbent_first_doc_fields']=V.verify_old(g,head,D[0],A.p)
    elif stage=='palette':
        t=time.perf_counter();arms=P.restore(A,M,prior['arms'],head);z['restore_seconds']=time.perf_counter()-t
        t=time.perf_counter();plan,ps=P.plan(A,M);z['palette_plan']=ps|dict(seconds=time.perf_counter()-t)
        pal,fs=P.fit(A,D,g,head,M,W,plan);z['palette_fit']=fs
        arms,cs=P.combine(A,arms,pal);z['combine']=cs
    elif stage=='uniform':
        arms,r=U.restore(A,D,g,head,M,W,prior['arms']);z['restore']=r
        t=time.perf_counter();plan,ps=P.plan(A,M);z['uniform_plan']=ps|dict(seconds=time.perf_counter()-t)
        u,fs=U.fit(A,M,plan);z['uniform_fit']=fs
        arms,cs=U.combine(A,arms,u);z['combine']=cs
    else:raise ValueError('stage')
    z['arms']={k:F.summary(A,head,v) for k,v in arms.items()}
    models={k:F.finalize(A,head,v) for k,v in arms.items()}
    def comparison(a,b):
        w,r,_,_=models[a];w0,r0,_,_=models[b];q=A.div(r,r0);p=A.shift(q,-8*(len(w)-len(w0)))
        return dict(raw=q,net=p,raw_log_diagnostic=A.log(q),net_log_diagnostic=A.log(p),
                    strictly_better=X.cmp(p[0],A.one[1])>0,identical_wire=w==w0)
    z['comparisons']={'fresh_all_vs_direct_combined':comparison('fresh_all','direct_combined')}
    if 'fresh_simple' in arms:
        z['comparisons']['fresh_all_vs_fresh_simple']=comparison('fresh_all','fresh_simple')
        z['comparisons']['fresh_simple_vs_direct_combined']=comparison('fresh_simple','direct_combined')
    w,r,_,_=models['fresh_all'];w0,r0,_,_=models['direct_combined']
    z['exact_byte_paths']=V.exact_paths(g,w,D[0]);z['replay_fresh']=V.replay(D,g,w,M,A.p,r)
    z['replay_direct']=V.replay(D,g,w0,M,A.p,r0)
    z['peak_process_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return z

if __name__=='__main__':
    path=Path(sys.argv[1]);head=bytes.fromhex(Path(sys.argv[2]).read_text());stage=sys.argv[3]
    prior=json.loads(Path(sys.argv[4]).read_text()) if stage!='seed' else None
    print(json.dumps(run(path,head,stage,prior)))
