"""Materialize actual BRC1 joint conditional table from directed source counts.
No old query and no accepted gain until exact whole source score.
"""
import argparse,json
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from context_suffix_learning import fit_op
from role_context_evidence import Box
from broad_role_transport import BroadBinary,BroadRole,Channel
from role_operator_library import Function,FunctionBank,Program,New,Ref,Binding,Policy
from latent_role_program import Writer,Selector
from pst_structured_memory_model import KeySpec
T0=perf_counter()
def main():
 p=argparse.ArgumentParser()
 for k in ('base','partition','means','out'):p.add_argument('--'+k,required=True)
 a=p.parse_args();old=Path(a.base).read_bytes();out=Path(a.out);J=json.loads(Path(a.means).with_suffix('.json').read_text());K=json.loads(Path(a.partition).with_suffix('.json').read_text());mask=Path(str(a.partition)+'.mask.private.bin').read_bytes()
 if J['source']!=K['source']or J['old_sha256']!=sha(old)or K['old_sha256']!=sha(old)or J['partition_sha256']!=sha(mask)or K['private_mask']['sha256']!=sha(mask):raise ValueError('actual same broad source counts and partition')
 r=J['row_counts'];L,H=r['celllo'],r['cellhi'];B=(Box(L[0],H[0],L[1],H[1]),Box(L[2],H[2],L[3],H[3]));n=r['calls'];bits=J['bits'];f=fit_op(n,B,r['count_denominator'],bits)
 if f is None:
  R=dict(source=J['source'],old_sha256=sha(old),bits=bits,status='neutral proposal only',candidate=False)
 else:
  op,lo,hi=f;k=KeySpec(False,());w=Writer(k,False,False);q=Selector(0,k,False,False)
  bank=FunctionBank((),(Function(1,0,op),));programs=(Program(1,(New(0,(Ref(0,0),)),)),);roles=(BroadRole(None,w,0),);policy=(Policy(Binding(0,(q,))),)
  C=BroadBinary(old,(Channel.fair(int.from_bytes(mask,'little')),),bank,programs,roles,policy);z=C.wire();D=BroadBinary.read(z)
  if D.wire()!=z:raise AssertionError('actual broad canonical CP')
  modes=[]
  for i in (0,1,2):
   q=D.with_mode(i).wire();P=atomic_bytes(str(out)+f'.mode{i}.proposal.private.bin',q);modes.append(dict(mode=i,cp_bytes=len(q),cp_sha256=P['sha256']))
  f0=op.eval((1,));f1=op.eval((-1,));fee=8*(len(z)-len(old))*(1<<bits)
  R=dict(source=J['source'],old_sha256=sha(old),bits=bits,status='actual source neutral all-use fitted BRC1 proposal',candidate=True,calls=n,roles=r['roles'],op_bytes=len(op.wire()),extra_bytes=len(z)-len(old),cp_bytes=len(z),row_means=[str(f0),str(f1)],neutral_jensen_lower_ticks=lo,neutral_jensen_upper_ticks=hi,neutral_jensen_paid_lower_ticks=lo-fee,physical_modes=modes)
 R.update(scope='source-derived full alphabet broad contiguous causal chain, first raw skip and first role fair; finite rate proposal not all-rate exclusion, actual score pending',full_seconds=perf_counter()-T0)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R.items()if k!='row_means'},sort_keys=True),flush=True)
if __name__=='__main__':main()
