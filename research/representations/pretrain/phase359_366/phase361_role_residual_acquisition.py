"""Actual source-born shared descriptor-role proposal from exact raw
query predictive residual. Every observed atom edge contributes its
conditional code posterior count and actual JQG2 source likelihood
contrast, no raw atom ID or source occurrence used by rule dispatch.
All observed one-field eq/inequality tests ranked via shared moments;
this is proposal acquisition, not exact fitted model performance.
"""
import pickle,json,hashlib,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict,Counter
from soft_atom_code import Bank,Chart
from joint_latent_parse import Limits,Refused
from subspan_role_program import Model,Test,Action

def main(sec,cells,work,limbs,out):
    t=time.monotonic();old,source,tickets,R=pickle.loads(Path('phase356_structured_donor_panel.private.bin').read_bytes());assert source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()and old==hashlib.sha256(Path('phase234_causal_query_library.private.bin').read_bytes()).hexdigest();L=Limits(work,cells,sec,bits=limbs);S=1<<32;D=[defaultdict(lambda:[0,0,0])for _ in range(7)];n=0;hits=0;occ=0;reason=None;W=sum(tickets)
    try:
        for words,ports,atoms,assignments,B in R:
            bank=Bank(atoms,L,bytes.fromhex(source),owner_certified=True);cache={}
            try:
                def features(w):
                    if w not in cache:
                        Q=[]
                        with Chart(bank,('raw',w),0,w)as C:
                            for e,p in C.occurrence_marginals():Q.append((C.n,e.start,e.end,bank.cost[e.atom],p))
                        cache[w]=Q
                    return cache[w]
                for j,Q in enumerate(assignments):
                    if not Q:continue
                    n0=len(Q);h0=sum(h for v,h in Q);hits+=h0
                    if not h0:continue # derivative exact zero
                    for s in range(2):
                        V=tuple(sorted({v[s]for v,h in Q}));H=Counter(v[s]for v,h in Q if h);k=len(V)
                        for w in V:
                            c=F(tickets[j+1],W*n0)*(H[w]-F(h0,k))
                            if not c:continue
                            for length,a,b,cost,p in features(w):
                                f=(1,b-a,a,length-b,cost,0,s);v=c*p;lo=v/(B[1]if v>0 else B[0]);hi=v/(B[0]if v>0 else B[1]);l=lo*S;u=hi*S;l0=l.numerator//l.denominator;u0=-((-u.numerator)//u.denominator);occ+=1
                                for i,x in enumerate(f):d=D[i][x];d[0]+=l0;d[1]+=u0;d[2]+=1
            finally:bank.close()
            n+=1
    except(Refused,MemoryError,TimeoutError)as e:reason=type(e).__name__+': '+str(e)
    complete=n==len(R)and reason is None;offers=[];seen=set()
    if complete:
        neutral=Model.neutral(context=1)
        for i,H in enumerate(D):
            if len(H)<2:continue
            A=sorted(H.items());total=[sum(x[j]for _,x in A)for j in range(3)];prefix=[0,0,0]
            for val,x in A:
                q0=tuple(prefix);prefix=[a+b for a,b in zip(prefix,x,strict=True)]
                for op,y in ((0,x),(1,prefix),(2,[a-b for a,b in zip(total,q0,strict=True)])):
                    # For subset suffix use directed sum of actual rows,
                    # not subtraction of independently rounded boxes.
                    if op==2:y=[sum(d[j]for a,d in A if a>=val)for j in range(3)]
                    T=Test(i,op,val);M=neutral.rule(0,(T,),Action(0,(0,1)),types=2);w=M.wire();assert Model.read(w)==M
                    if w in seen:continue
                    seen.add(w);offers.append(dict(test=[i,op,val],derivative_ticks=y[:2],occurrence_terms=y[2],program_bytes=len(w),program_sha256=hashlib.sha256(w).hexdigest()))
        offers.sort(key=lambda a:(-a['derivative_ticks'][0],a['program_bytes'],a['test']));best=offers[0]if offers else None
        if best and best['derivative_ticks'][0]>0:
            T=Test(*best['test']);M=neutral.rule(0,(T,),Action(0,(0,1)),types=2);Path(out+'.role.private.bin').write_bytes(M.wire())
    else:best=None
    B=dict(scope='actual shared structural atom-role proposal from raw JQG2 likelihood derivative at neutral independent prior donor weights; no full fit or semantic claim',frames=n,expected=len(R),complete=complete,reason=reason,raw_hits=hits,occurrence_terms=occ,offers=len(offers),positive_lower=sum(x['derivative_ticks'][0]>0 for x in offers),best=best,top=offers[:8],scale_bits=32,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
