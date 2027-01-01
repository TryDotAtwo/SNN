"""Actual complete authorized structured raw TRAIN query source score.
One positive soft code-parse relation composition vs same exact raw marginals
and same already paid JQG2 renderer; old full query likelihood reused.
No labels, new corpus, heldout or raw observer replay.
"""
import json,pickle,hashlib,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from joint_latent_parse import Limits,Arithmetic,Refused
from structured_soft_relation import Factors,Model
from soft_atom_code import Bank,Chart
from phase233_causal_query_fit import fit_rate
from predictive_state_operations import ticks

def main(sec,cells,work,precision,limbs,out):
    t=time.monotonic();oldhash,source,tickets,R=pickle.loads(Path('phase356_structured_donor_panel.private.bin').read_bytes());old=Path('phase234_causal_query_library.private.bin').read_bytes();assert oldhash==hashlib.sha256(old).hexdigest()and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()and len(R)==1000;L=Limits(work,cells,sec,bits=limbs);A=Arithmetic(L,precision);weights=tuple(F(v,sum(tickets[1:]))for v in tickets[1:]);V=[[],[]];H=Counter();n=0;reason=None;S=1<<24;maxcells=0
    try:
        for words,ports,atoms,assignments,B in R:
            # Dictionary is derived only from the observed source in the
            # actual frame. Runtime private raw data never part of CP.
            bank=Bank(atoms,L,bytes.fromhex(source),owner_certified=True)
            try:
                def moment(ns,w):
                    x=Chart(bank,('raw',ns,w),ns,w)
                    try:return x.counts()
                    finally:x.close()
                F0=Factors(A,words,ports,moment);T=[A.zero,A.zero]
                for j,Q in enumerate(assignments):
                    g,h,active,k=F0.table(Q);H['recipe_tables_active']+=active;H['positive_assignments']+=k
                    if active:
                        H['joint_hit_tables']+=bool(g[1]);H['detached_hit_tables']+=bool(h[1]);m0=A.div(g,A.bound(*B));m1=A.div(h,A.bound(*B))
                    else:m0=m1=A.one
                    for i,m in enumerate((m0,m1)):T[i]=A.add(T[i],A.mul(A.number(weights[j]),m))
                for i,p in enumerate(T):V[i].append(tuple(F(x)for x in p))
            finally:bank.close()
            n+=1
            if n%100==0:print('complete frames',n,'seconds',round(time.monotonic()-t,2),flush=True)
    except (Refused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    complete=n==len(R)and reason is None;score=[]
    if complete:
        for i,Q in enumerate(V):
            fd=bool(i);U=sum(ticks(max(F(1),b),24)[1]for a,b in Q);fee=8*(len(Model(old,F(1,2),fd).wire())-len(old));offers=fit_rate(Q,24);best=None
            for x,lo,hi,upper in offers:
                cp=Model(old,x,fd).wire();assert Model.read(cp).wire()==cp;f=8*(len(cp)-len(old));p=(lo/S-f,hi/S-f,lo/S,hi/S,len(cp),x)
                if best is None or p[0]>best[0]:best=p
            b=best;score.append(dict(detached=fd,free_event_raw_upper_bits=U/S,min_fee_bits=fee,all_rate_paid_upper_bits=min(a[3]for a in offers)/S-fee,point_paid_bits=[b[0],b[1]],point_raw_bits=[b[2],b[3]],point_cp_bytes=b[4],point_rate=[b[5].numerator,b[5].denominator]));
            if b[0]>0:Path(out+f'.{i}.proposal.private.bin').write_bytes(Model(old,b[5],fd).wire())
        Path(out+'.private.bin').write_bytes(pickle.dumps((oldhash,source,V),protocol=5))
    O=dict(scope='actual same structured raw TRAIN positive soft code-parse atom composition reweights prior accepted JQG2 recipe donor assignments; detached EXACT same raw candidate marginals per complete Cartesian domain; complete directed source only, no independent quality or new runtime',frames=n,expected=len(R),complete=complete,reason=reason,geometry=dict(H),scores=score,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(O,indent=2));return O
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]),indent=2))
