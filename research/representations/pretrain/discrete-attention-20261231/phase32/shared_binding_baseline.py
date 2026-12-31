"""Compute frozen old independent proper answer law on already authorized FIT."""
import json,math,time,sys,hashlib
from pathlib import Path
from multiworld_role_learner import read
from multiworld_role_deploy import load
if __name__=='__main__':
 p=Path('squall_multiworld_independent_refined_full.bin');M=load(p.read_bytes());D=read(sys.argv[1]);R=[];nll=0.;t=time.perf_counter()
 for i,(gid,q,W)in enumerate(D):
    row=[]
    for T,y in W:
        B=M.probability(q,T,y);assert 0<B<=1;row.append([str(B.numerator),str(B.denominator)]);nll+=math.log(B.denominator)-math.log(B.numerator)
    R.append(row)
    if i%100==0:print(i,nll,time.perf_counter()-t,flush=True)
 Path(sys.argv[2]).write_text(json.dumps(dict(source_cp=hashlib.sha256(p.read_bytes()).hexdigest(),groups=len(R),nll=nll,elapsed=time.perf_counter()-t,probabilities=R)))
 print('BASE_NLL',nll,'sec',time.perf_counter()-t,flush=True)
