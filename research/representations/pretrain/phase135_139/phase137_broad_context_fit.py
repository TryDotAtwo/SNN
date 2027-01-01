"""Actual source-learned BRC1 operation bank on native FNG suffix tree.
Directed neutral posterior surrogate and actual code, no actual gain
until complete directed causal score. Priority deferrals not exclusion.
"""
import argparse,json,math,resource,hashlib
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from collections import Counter
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import fngbase
from frozen_context_native import ExactFrozen
from phase137_broad_context_counts import LeafCount
from context_suffix_learning import fit_op,local_fee
from role_context_evidence import Box
from broad_role_transport import BroadBinary,BroadRole,Channel
from role_operator_library import Function,FunctionBank,Program,New,Ref,Binding,SuffixPolicy
from latent_role_program import Op,Writer,Selector
from pst_structured_memory_model import KeySpec
from causal_native_package import u,blob
from predictive_state_operations import Work,Refused
T0=perf_counter()
def jensen_upper(B,den,bits):
 # KL Bernoulli(q||fair)≤(2q−1)^2/ln2, and 1/ln2<3/2.
 # This upper is ONLY on neutral expected-log surrogate.
 z=F(0)
 for b in B:
  n=b.pl+b.ml;d=max(abs(b.pl-b.mh),abs(b.ph-b.ml))
  if n:z+=min(F(b.ph+b.mh,den),F(3*d*d,2*n*den))
  elif b.ph+b.mh:z+=F(b.ph+b.mh,den)
 q=z*(1<<bits);return -(-q.numerator//q.denominator)
def materialize(old,mask,M,ids,F0,word):
 if not ids:return None
 keys=tuple(sorted(set(F0[i][0].wire()for i in ids)));I={w:i for i,w in enumerate(keys)};ops=tuple(Op.read(w)for w in keys)
 bank=FunctionBank((),tuple(Function(1,0,x)for x in ops));programs=tuple(Program(1,(New(i,(Ref(0,0),)),))for i in range(len(ops)));k=KeySpec(False,());sel=(Selector(0,k,False,False),);w=Writer(k,False,False)
 default=None;rules=[]
 for i in ids:
  q=Binding(I[F0[i][0].wire()],sel)
  if not word[i]:default=q
  else:rules.append((word[i],q))
 C=BroadBinary(old,(Channel.fair(mask),),bank,programs,(BroadRole(None,w,0),),(SuffixPolicy(default,tuple(rules)),));z=C.wire();D=BroadBinary.read(z)
 if D.wire()!=z:raise AssertionError('actual broad library codec')
 return D,z
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','means','counts','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();out=Path(a.out);W=Work(math.inf,math.inf,a.seconds)
 J=json.loads(Path(a.counts).with_suffix('.json').read_text());K=json.loads(Path(a.means).with_suffix('.json').read_text());P=json.loads(Path(a.partition).with_suffix('.json').read_text());mask=Path(str(a.partition)+'.mask.private.bin').read_bytes()
 if any(x['source']!=I or x['old_sha256']!=sha(old)for x in (J,K,P))or J['partition_sha256']!=sha(mask)or K['partition_sha256']!=sha(mask)or J['mean_sha256']!=K['mean_packet']['sha256']or P['private_mask']['sha256']!=sha(mask):raise ValueError('actual same source broad packets')
 B0=ExactFrozen(fngbase(old));word=(b'',*B0.contexts);parent=tuple(B0.parent);N=len(word);bits=J['bits'];S=1<<bits;den=K['row_counts']['count_denominator']
 b=Path(str(a.counts)+'.counts.private.bin').read_bytes();import ctypes as C
 if len(b)!=J['count_packet']['bytes']or sha(b)!=J['count_packet']['sha256']or len(b)!=N*C.sizeof(LeafCount)or J['base_sha256']!=sha(B0.cp):raise ValueError('actual same old native leaf count hierarchy')
 A=(LeafCount*N).from_buffer_copy(b);D=[];n=[];ch=[[]for _ in word];I0=[[]for _ in word];F0={};stats=Counter();t=perf_counter()
 for i,x in enumerate(A):
  n.append(int(x.calls));d=[y.value()for y in x.celllo];h=[y.value()for y in x.cellhi];D.append((Box(d[0],h[0],d[1],h[1]),Box(d[2],h[2],d[3],h[3])))
 for i in range(N-1,0,-1):
  p=parent[i]
  if not 0<=p<i:raise ValueError('actual canonical old suffix parent')
  ch[p].append(i);n[p]+=n[i];D[p]=tuple(a+b for a,b in zip(D[p],D[i]))
 if n[0]!=K['row_counts']['calls']:raise ValueError('actual same complete source calls')
 # Empty literal(s) alias the same executable default. Root is the
 # only offered empty literal; if canonical empty child exists,
 # keep its children as root alternatives, not duplicate policy.
 for i in range(N):
  if i and not word[i]:stats['duplicate_empty_literal_deferred']+=1;continue
  if not n[i]:continue
  U=jensen_upper(D[i],den,bits)
  rule_min=0 if not word[i]else min(len(blob(word[i][::-1]))+len(u(0)),len(u(0))+len(blob(b''))+len(u(0)))
  if U<=8*rule_min*S:stats['context_surrogate_priority_deferred']+=1;continue
  q=fit_op(n[i],D[i],den,bits)
  if q is not None:F0[i]=q
  stats['fit_context_nodes']+=1;W.charge(1,N+len(F0),'actual source FNG context operation proposal')
 sel=(Selector(0,KeySpec(False,()),False,False),);outcomes=[];seen=set()
 for route in ('direct','optimistic_shared'):
  Z=[(0,(),0,0)for _ in word]
  for j in range(N-1,-1,-1):
   x=sum(Z[k][0]for k in ch[j]);A0=tuple(i for k in ch[j]for i in Z[k][1]);l=sum(Z[k][2]for k in ch[j]);h=sum(Z[k][3]for k in ch[j]);q=(x,A0,l,h)
   if j in F0:
    op,l,h=F0[j];v=l-8*S*local_fee(op,word[j],N-1,sel,route)
    if v>q[0]:q=(v,(j,),l,h)
   Z[j]=q;W.charge(1,N+len(q[1]),'actual natural suffix tree context priority')
  v,ids,l,h=Z[0];C0=materialize(old,int.from_bytes(mask,'little'),None,ids,F0,word)
  if C0 is None:outcomes.append(dict(route=route,status='OFF proposal'));continue
  C1,b=C0;key=sha(b)
  if key in seen:outcomes.append(dict(route=route,status='same canonical proposal'));continue
  seen.add(key);atomic_bytes(str(out)+'.'+route+'.proposal.private.bin',b)
  # Exact causal mapping to old context ancestor, source actual
  # deployment semantics of longest retained raw suffix.
  chosen=set(ids);mapping=[];codes={C1.bank.functions[z.program].body.wire():z.program for z in C1.policies[0].bindings()}
  for i in range(N):
   a0=i
   while a0 not in chosen and a0:a0=parent[a0]
   mapping.append(-1 if a0 not in chosen else codes[F0[a0][0].wire()])
  import struct
  q=atomic_bytes(str(out)+'.'+route+'.leaf_map.private.bin',b''.join(struct.pack('<i',x)for x in mapping))
  fee=8*(len(b)-len(old))*S;outcomes.append(dict(route=route,status='actual canonical BRC1 context proposal; full score pending',rules=len(C1.policies[0].rules),operations=len(C1.bank.functions),selected_source_contexts=len(ids),cp_bytes=len(b),cp_sha256=key,extra_bytes=len(b)-len(old),neutral_jensen_lower_ticks=l,neutral_jensen_upper_ticks=h,neutral_jensen_paid_lower_ticks=l-fee,leaf_map=q))
 R=dict(source=I,old_sha256=sha(old),bits=bits,all_contexts=N,calls=n[0],fit_stats=dict(stats),outcomes=outcomes,materialized=len(seen),full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual natural old causal suffix-tree data source neutral EM proposal; local code proxies not exclusion, full BRC CP tariff, direct positive causal scoring required; no old replay or heldout')
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps(R,sort_keys=True),flush=True)
if __name__=='__main__':main()
