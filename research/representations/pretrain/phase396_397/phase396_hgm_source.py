"""Actual whole-field HGM role-local hierarchy over accepted RCR1.
One finite input descriptor proposal of all positive child lenses, both
field types, matched pooled/split-child law; explicit unit symmetric
initial keep/expand tickets, not selected on heldout or answer labels.
Compare proper full raw probability to exact previous root law.
"""
from pathlib import Path
from recovered_source_base import fields,descriptor,u
from recovered_causal_role_grammar import extended
from phase170_ppm_reserve_grammar import prefix_inv,get,Grammar
from hierarchical_grammar_kernel import Model,Adaptive
from hierarchical_role_lens import RootProvider,Hierarchy,Lens,Alternative
from point_role_writer import Template
from joint_latent_parse import Limits,Refused
from fractions import Fraction as F
from collections import Counter
from big_factor_log_intervals import bounded
import json,struct,sys,time,resource

def main(sec,cells,work,out):
 t=time.monotonic();I=fields();G=Grammar.read(Path('phase389_consensus_grammar_5.private.bin').read_bytes());old=Path('phase391_causal_role_grammar.1.private.bin').read_bytes();P=RootProvider(G);L=[];R=[];n=P.types
 for q in json.loads(Path('phase392_nested_strong_grammar.private.json').read_text()):
  i,k=q['role'];s=P.schemas[i][k];a=tuple(bytes.fromhex(x)for x in q['anchors']);sig=tuple((s[0],(n+j,))for j in range(len(a)-1));n+=len(sig);R.append((i,k,len(L)));L.append(Lens(s,(Alternative(Template(a,sig),(-1,)*len(sig)),),tickets=(1,1)))
 H=Hierarchy(n,tuple(L),tuple(sorted(R)));M=Model(old,H,mode=3,read_mask=3,write_mask=3,prefix=True);M0=Model(old,H,mode=0,read_mask=3,write_mask=3,prefix=True);assert Model.read(M.wire()).wire()==M.wire();Z=Limits(work,cells,sec);A=Adaptive(M,Z,owner_certified=True);pp,G0,lam,cfg=M.base_parts();assert G0.wire()==G.wire();d=descriptor(I)[0];assert pp==d;p=4;V=[]
 for _ in range(6):v,p=get(pp,p);V.append(v)
 assert p==len(pp);L0=((V[2],V[3]),(V[4],V[5]));B=Path('recovered_ppm_byte.private.bin').read_bytes();nraw=sum(len(a)+len(b)for a,b in I);assert struct.unpack_from('<Q',B,4)[0]==nraw;prec=(nraw*128).bit_length();pos=12;F0=[[Counter(),Counter()]for _ in range(3)];FR=[[Counter(),Counter()]for _ in range(2)];count=0;reason=None;receipt=None
 def add(C,x):C[x.numerator]+=1;C[x.denominator]-=1
 def interval(V):return [float(bounded(V[0].items(),F(1,128))[0]),float(bounded(V[1].items(),F(1,128))[1])]
 try:
  for a,b in I:
   for j,w in enumerate((a,b)):
    rows=tuple(struct.iter_unpack('<QqQq',B[pos:pos+32*len(w)]));pos+=32*len(w);PL=prefix_inv(rows,prec,True);PU=prefix_inv(rows,prec,False);A.prepare(w,j);E=A.pending[2];X=A.base.matches(w);a2,b2=L0[j];r=F((a2+b2)**(len(w)+1),a2*b2**len(w));Q=[]
    for mode in (-1,0,3):
     if mode==-1:l=extended(A.base,w,j,X,PL,PU,prec,True,cfg[2],E);h=extended(A.base,w,j,X,PL,PU,prec,False,cfg[2],E)
     else:l=A.ratio(w,j,PL,PU,prec,True,mode=mode);h=A.ratio(w,j,PL,PU,prec,False,mode=mode)
     q=(1-lam+lam*F(l)*r,1-lam+lam*F(h)*r);assert 0<q[0]<=q[1];Q.append(q)
    for k,q in enumerate(Q):add(F0[k][0],q[0]);add(F0[k][1],q[1])
    for k,q in enumerate(Q[1:]):add(FR[k][0],q[0]/Q[0][1]);add(FR[k][1],q[1]/Q[0][0]);
    A.update(w,j);count+=1
   if count%100==0:print('complete fields',count,'seconds',round(time.monotonic()-t,2),flush=True)
  receipt=A.receipt();state=A.state_wire()
 except (Refused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
 finally:A.close()
 result=dict(scope='actual full TRAIN input-only HGM nested raw role law over RCR1; same code/state and matched split vs pooled child namespaces, initial unit symmetric gate, not quality',fields=count,expected=2*len(I),reason=reason,complete=count==2*len(I)and not reason,old_cp_bytes=len(old),candidate_cp_bytes=len(M.wire()),lenses=len(H.lenses),children=len(H.child_signatures),named=Z.receipt(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,receipt=receipt)
 if result['complete']:
  FEE=8*(len(M.wire())-len(old));result['old_ratio']=interval(F0[0]);result['results']=[dict(mode=m,raw_delta=interval(V),paid_initial=[x-FEE for x in interval(V)],full_add_state_paid=[x-FEE-8*len(state) for x in interval(V)])for m,V in zip(('typed','pooled'),FR)];Path(out+'.private.bin').write_bytes(M.wire());Path(out+'.state.private.bin').write_bytes(state)
 Path(out+'.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
