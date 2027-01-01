"""Actual same structured TRAIN new raw support via atom identity +
observed residual form recombination, proper query-only expert and exact
matched detached identity marginals. Prior accepted renderer unchanged.
No answer file, heldout or raw old observer replay.
"""
import json,pickle,base64,hashlib,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from joint_latent_parse import Limits,Arithmetic,Refused
from structured_soft_relation import Factors
from structured_form_recombination import Recombine,Model
from soft_atom_code import Bank,Chart
from phase234_query_library import decode as decode_old
from phase233_causal_query_fit import fit_rate
from predictive_state_operations import ticks

def main(sec,cells,work,precision,limbs,out):
    t=time.monotonic();oldhash,source,tickets,R=pickle.loads(Path('phase356_structured_donor_panel.private.bin').read_bytes());old=Path('phase234_causal_query_library.private.bin').read_bytes();Z=Path('prontoqa_train_inputs.jsonl').read_bytes();assert oldhash==hashlib.sha256(old).hexdigest()and source==hashlib.sha256(Z).hexdigest()and len(R)==1000;X=tuple(base64.b64decode(r['query'],validate=True)for r in map(json.loads,Z.splitlines()));assert len(X)==len(R);_,_,G,D,w=decode_old(old);L=Limits(work,cells,sec,bits=limbs);A=Arithmetic(L,precision);weights=tuple(F(v,sum(tickets[1:]))for v in tickets[1:]);V=[[],[]];H=Counter();peak=Counter();n=0;reason=None;S=1<<24
    try:
        for (words,ports,atoms,assignments,B),target in zip(R,X,strict=True):
            bank=Bank(atoms,L,bytes.fromhex(source),owner_certified=True);cache={}
            try:
                def both(ns,w):
                    k=(ns,w)
                    if k not in cache:
                        with Chart(bank,('raw',ns,w),ns,w)as C:
                            d=defaultdict(F);R0=[]
                            for e,q in C.occurrence_marginals():
                                d[e.atom]+=q;R0.append((e.atom,w[:e.start],w[e.end:],q))
                            cache[k]=(dict(d),tuple(R0))
                    return cache[k]
                F0=Factors(A,words,ports,lambda ns,w:both(ns,w)[0]);R0=Recombine(A,atoms,F0.C,lambda ns,w:both(ns,w)[1]);T=[A.zero,A.zero];oldhit=False;newhit=[False,False]
                for j,(Q,r)in enumerate(zip(assignments,D,strict=True)):
                    inv=tuple(set(tuple(E[k]for k in r.render.variables)for E in r.render.inverse(target,L)));g,h,q=R0.table(Q,inv);active=q['active'];H['active_recipe_tables']+=active;oldhit|=any(h0 for v,h0 in Q)
                    if active:
                        H['joint_hit_tables']+=bool(g[1]);H['detached_hit_tables']+=bool(h[1]);H['joint_new_hit_tables']+=bool(g[1])and not any(h0 for v,h0 in Q);H['detached_new_hit_tables']+=bool(h[1])and not any(h0 for v,h0 in Q);newhit[0]|=bool(g[1]);newhit[1]|=bool(h[1]);peak['forms']=max(peak['forms'],*q['forms']);peak['identities']=max(peak['identities'],*q['identities']);peak['nonzero_joint']=max(peak['nonzero_joint'],q['nonzero_joint']);m0=A.div(g,A.bound(*B));m1=A.div(h,A.bound(*B))
                    else:m0=m1=A.one
                    for i,m in enumerate((m0,m1)):T[i]=A.add(T[i],A.mul(A.number(weights[j]),m))
                H['prior_old_recipe_hit_frames']+=oldhit
                H['joint_new_raw_support_frames']+=newhit[0]and not oldhit;H['detached_new_raw_support_frames']+=newhit[1]and not oldhit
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
    O=dict(scope='actual complete structured TRAIN raw query identity/form recombination, newly reachable raw outputs beyond original complete donor tuples, coupled prior identity factor and exact detached same identity marginals, same prior renderer/old reserve; source only',frames=n,expected=len(R),complete=complete,reason=reason,geometry=dict(H),peak=dict(peak),scores=score,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(O,indent=2));return O
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]),indent=2))
