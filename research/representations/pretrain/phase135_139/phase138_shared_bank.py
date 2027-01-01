"""Actual shared rate-bank source proposal with inherited leaf policy.
All source-derived rate tables are offered once. Float vector DP is
priority only for a fixed physical packed override layout; each
materialized source policy is then repriced with actual canonical
LeafPolicy and exact directed neutral counts. Other layouts/rates
and larger banks deferred. No old replay or score claim.
"""
import argparse,json,math,resource,ctypes as C
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from collections import Counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import fngbase
from frozen_context_native import ExactFrozen
from phase137_broad_context_counts import LeafCount
from phase137_broad_context_fit import jensen_upper
from context_suffix_learning import fit_op
from role_context_evidence import Box
from role_context_partition import row_score
from role_operator_library import Function,FunctionBank,Program,New,Ref,Binding,policy_wire
from leaf_role_policy import LeafPolicy
from broad_role_transport import BroadBinary,BroadRole,Channel
from latent_role_program import Op,Writer,Selector
from pst_structured_memory_model import KeySpec
from causal_native_package import u,blob
from predictive_state_operations import Work,Refused,ticks
from pst_structured_memory_fit import Physical
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','means','counts','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');out=Path(a.out)
 J=json.loads(Path(a.counts).with_suffix('.json').read_text());K=json.loads(Path(a.means).with_suffix('.json').read_text());P=json.loads(Path(a.partition).with_suffix('.json').read_text());mask=Path(str(a.partition)+'.mask.private.bin').read_bytes()
 if any(x['source']!=I or x['old_sha256']!=sha(old)for x in(J,K,P))or J['partition_sha256']!=sha(mask)or J['mean_sha256']!=K['mean_packet']['sha256']:raise ValueError('actual same source representation')
 B=ExactFrozen(fngbase(old));word=(b'',*B.contexts);parent=tuple(B.parent);N=len(word);bits=J['bits'];S=1<<bits;den=K['row_counts']['count_denominator']
 b=Path(str(a.counts)+'.counts.private.bin').read_bytes()
 if len(b)!=N*C.sizeof(LeafCount)or sha(b)!=J['count_packet']['sha256']or J['base_sha256']!=sha(B.cp):raise ValueError('actual immutable context counts')
 A=(LeafCount*N).from_buffer_copy(b);D=[];n=[];rawlo=[];rawhi=[]
 for x in A:
  n.append(int(x.calls));l=tuple(y.value()for y in x.celllo);h=tuple(y.value()for y in x.cellhi);rawlo.append(l);rawhi.append(h);D.append((Box(l[0],h[0],l[1],h[1]),Box(l[2],h[2],l[3],h[3])))
 nn=n[:]
 for i in range(N-1,0,-1):
  j=parent[i];nn[j]+=nn[i];D[j]=tuple(a+b for a,b in zip(D[j],D[i]))
 # Every rate offered from old native suffix hierarchy; no one
 # manually chosen frequency bin. Same actual surrogate gate as
 # the earlier complete context proposal stage; deferred not excluded.
 M={};stat=Counter();t=perf_counter();tariff_bits=(N-1).bit_length()+1
 for i in range(N):
  if not nn[i]or i and not word[i]:continue
  if i and jensen_upper(D[i],den,bits)<=tariff_bits*S:stat['rate_priority_deferred']+=1;continue
  v=fit_op(nn[i],D[i],den,bits)
  if v is not None:M[v[0].wire()]=v[0]
  W.charge(1,N+len(M),'actual source shared operation rate dictionary')
 if not M:raise Refused('actual no nonneutral shared rate proposal')
 ops=tuple(M[k]for k in sorted(M));K0=len(ops);phys.admit(N*K0*(8*3+2)+N*64);logs=[];logpos=[]
 for op in ops:
  f,g=op.eval((1,)),op.eval((-1,));z=tuple(ticks(1+x,bits)[0]for x in (f,-f,g,-g));logs.append(z);logpos.append(tuple(x>=0 for x in (f,-f,g,-g)))
 L=np.asarray(rawlo,np.float64)/float(den);H=np.asarray(rawhi,np.float64)/float(den);T=np.asarray(logs,np.float64)/float(S);P0=np.asarray(logpos,bool)
 # Float only chooses a source policy for each actual shared op.
 # Exact directed lower and full physical price recomputed below.
 G=L@np.where(P0,T,0.).T+H@np.where(~P0,T,0.).T
 C0=np.zeros_like(G);C1=G;D0=np.zeros((N,K0),bool);D1=np.ones((N,K0),bool)
 for j in range(N-1,0,-1):
  p=parent[j];x=C0[j];y=C1[j]
  if word[j]:
   d0=y-tariff_bits>x;d1=y>=x-tariff_bits;D0[j]=d0;D1[j]=d1
   C0[p]+=np.where(d0,y-tariff_bits,x);C1[p]+=np.where(d1,y,x-tariff_bits)
  else:C0[p]+=x;C1[p]+=y
  W.charge(K0,N*K0,'actual packed old-ID inherited-policy priority')
 root1=C1[0]>C0[0];pred=np.maximum(C0[0],C1[0]);del C0,C1,G,L,H,T,P0
 channel=Channel.fair(int.from_bytes(mask,'little'));k=KeySpec(False,());q=Selector(0,k,False,False);role=BroadRole(None,Writer(k,False,False),0);binding=Binding(0,(q,));best=None;seen=0
 # Logical fixed packed override tariff, canonical LeafPolicy may
 # actually be smaller/larger via header/tariff. Exact every
 # materialized candidate, no FP dominance/exclusion.
 for k0 in np.argsort(-pred,kind='stable'):
  k0=int(k0);op=ops[k0];labels=np.empty(N,bool);labels[0]=root1[k0];rules=[]
  for i in range(1,N):
   p=parent[i];v=D1[i,k0]if labels[p]else D0[i,k0];labels[i]=v
   if v!=labels[p]:
    if not word[i]:raise AssertionError('actual duplicate empty suffix override')
    rules.append((i,binding if v else None))
  if not labels.any():continue
  policy=LeafPolicy(B,binding if labels[0]else None,tuple(rules))
  # All-history semantic leaf lookup proof via actual old tree.
  if any((v is not None)!=bool(z)for v,z in zip(policy.compiled_leaves(),labels)):raise AssertionError('actual source inherited policy equality')
  idx=np.flatnonzero(labels);n0=sum(n[i]for i in idx);l=[sum(rawlo[i][j]for i in idx)for j in range(4)];h=[sum(rawhi[i][j]for i in idx)for j in range(4)]
  R=(Box(l[0],h[0],l[1],h[1]),Box(l[2],h[2],l[3],h[3]));lo,hi=row_score(n0,tuple(enumerate(R)),den,bits,lambda i:(1+op.eval((1 if i==0 else -1,)))/2)
  bank=FunctionBank((),(Function(1,0,op),));program=Program(1,(New(0,(Ref(0,0),)),))
  fee=4+len(u(len(old)))+1+len(u(1))+len(blob(channel.wire()))+len(blob(bank.wire()))+len(u(1))+len(blob(program.wire()))+len(u(1))+len(blob(role.wire()))+len(blob(policy_wire(policy)))
  score=lo-8*fee*S;seen+=1
  if best is None or score>best[0]:best=(score,lo,hi,fee,bank,program,policy,n0,len(rules))
  W.charge(N,N+len(rules),'actual exact priced shared rate policy proposal')
 if best is None:raise Refused('actual no materialized nonneutral shared policy')
 z,lo,hi,fee,bank,program,policy,n0,nrules=best;M0=BroadBinary(old,(channel,),bank,(program,),(role,),(policy,),0);cp=M0.wire()
 if len(cp)-len(old)!=fee or BroadBinary.read(cp).wire()!=cp:raise AssertionError('actual whole shared BRC exact tariff')
 q=atomic_bytes(str(out)+'.proposal.private.bin',cp)
 R=dict(source=I,old_sha256=sha(old),bits=bits,contexts=N,source_rates=K0,materialized=seen,source_priority_stats=dict(stat),packed_override_tariff_bits=tariff_bits,rules=nrules,active_calls=n0,cp_bytes=len(cp),extra_bytes=fee,cp_sha256=q['sha256'],neutral_jensen_lower_ticks=lo,neutral_jensen_upper_ticks=hi,neutral_jensen_paid_lower_ticks=z,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='one shared actual source-derived conditional table dictionary, inherited arbitrary old-leaf contexts; FP DP priority under explicit fixed-width bitpack tariff, exact per-materialized policy counts and canonical complete CP; larger bank/other rates unmet')
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
