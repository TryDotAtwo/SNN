"""Actual proper complete raw source HRC selected causal composition.
Same input-only root source, same strongest RCR and gates, matched exact
linked/detached/direct-union/neutral controls. One explicit unit ticket
proposal; separately certified all-local-rate upper covers all shared
rates for selected operation only. No frozen validation access.
"""
from pathlib import Path
from recovered_source_base import fields,descriptor
from phase170_ppm_reserve_grammar import prefix_inv,get,Grammar
from hierarchical_role_lens import RootProvider,Hierarchy
from hierarchical_relation_acquire import Candidate
from hierarchical_relational_grammar import Model,Adaptive
from hrc_rate_upper import ratio as upper
from joint_latent_parse import Limits,Refused
from fractions import Fraction as F
from collections import Counter
from big_factor_log_intervals import bounded
import time,sys,json,struct,resource

def main(sec,cells,work,out):
 t=time.monotonic();I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());old=Path('phase391_causal_role_grammar.1.private.bin').read_bytes();P=RootProvider(G);H=Hierarchy.read(Path('phase398_hro_acquisition.whole_hierarchy.private.bin').read_bytes(),P);c=Candidate.read(Path('phase398_hro_acquisition.candidate.private.bin').read_bytes());J,Q=c.materialize(P,H);M=Model(old,J,Q,tickets=(1,1),read_mask=3,mode=0);assert Model.read(M.wire()).wire()==M.wire();L=Limits(work,cells,sec);E=Adaptive(M,L,controls=(0,1,2,3),owner_certified=True);pp,G0,lam,cfg=M.grammar().base_parts();assert G0.wire()==G.wire()and pp==descriptor(I)[0];p=4;V=[]
 for _ in range(6):v,p=get(pp,p);V.append(v)
 assert p==len(pp);H0=((V[2],V[3]),(V[4],V[5]));B=Path('recovered_ppm_byte.private.bin').read_bytes();N=sum(len(a)+len(b)for a,b in I);assert struct.unpack_from('<Q',B,4)[0]==N;prec=(N*128).bit_length();pos=12;F0=[[Counter(),Counter()]for _ in range(4)];FJ=[[Counter(),Counter()]for _ in range(3)];U=Counter();num=0;reason=None;receipt=None;state=None
 def add(C,x):C[x.numerator]+=1;C[x.denominator]-=1
 def interval(A):return [float(bounded(A[0].items(),F(1,128))[0]),float(bounded(A[1].items(),F(1,128))[1])]
 try:
  for a,b in I:
   for j,w in enumerate((a,b)):
    rows=tuple(struct.iter_unpack('<QqQq',B[pos:pos+32*len(w)]));pos+=32*len(w);PL=prefix_inv(rows,prec,True);PU=prefix_inv(rows,prec,False);a0,b0=H0[j];r=F((a0+b0)**(len(w)+1),a0*b0**len(w));Q0=[]
    for k in (0,1,2,3):
     lo=E.ratio(w,j,PL,PU,prec,True,mode=k);hi=E.ratio(w,j,PL,PU,prec,False,mode=k);q=(1-lam+lam*F(lo)*r,1-lam+lam*F(hi)*r);assert 0<q[0]<=q[1];Q0.append(q);add(F0[k][0],q[0]);add(F0[k][1],q[1])
    for k in (0,1,2):add(FJ[k][0],Q0[k][0]/Q0[3][1]);add(FJ[k][1],Q0[k][1]/Q0[3][0]);
    u=upper(E,w,j,PL,PU,prec,mode=0,owner_certified=True);add(U,(1-lam+lam*F(u)*r)/Q0[3][0]);E.update(w,j);num+=1
   if num%100==0:print('complete source fields',num,'seconds',round(time.monotonic()-t,2),flush=True)
  receipt=E.receipt();state=E.additional_boundary_state()
 except (Refused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
 finally:E.close()
 FEE=8*(len(M.wire())-len(old));O=dict(scope='actual TRAIN full raw all-path HRC causal two-edge composition and matched detach/direct/neutral source laws over prior RCR, all shared rates upper only on selected operation; no frozen labels/test',fields=num,expected=2*len(I),complete=num==2*len(I)and not reason,reason=reason,old_cp_bytes=len(old),candidate_cp_bytes=len(M.wire()),initial_fee_bits=FEE,projected_lenses=len(J.lenses),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,named=L.receipt(),receipt=receipt)
 if O['complete']:
  O['old_raw_ratio']=interval(F0[3]);O['results']=[dict(mode=m,raw_delta=interval(v),paid=[x-FEE-8*len(state)for x in interval(v)])for m,v in zip(('linked','detached','direct_union'),FJ)];f=float(bounded(U.items(),F(1,128))[1]);O['all_local_rate_linked_raw_upper']=f;O['all_local_rate_linked_paid_upper']=f-FEE-8*len(state);O['additional_persistent_state_bytes']=len(state);Path(out+'.private.bin').write_bytes(M.wire())
 Path(out+'.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
