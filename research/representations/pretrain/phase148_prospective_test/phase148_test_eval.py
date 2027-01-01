"""Frozen one-use full-document heldout evaluator, same target geometry.
One original DGR target+set query pass, one old FNG leaf pass, proper
decoded BOP and ROP/control corrections. No training or new proposals.
"""
import argparse,json,math,resource
from pathlib import Path
from time import monotonic,perf_counter
START=monotonic();FAIL_PATH=None;FAIL_FREEZE=None
from phase147_wikitext_test import frozen,model_bytes,admitted
from raw_lm_assay import Product,atomic_json,shafile,remaining,rss,as_cap
from phase131_dgr_frozen_ledger import source_identity
from phase134_role_bound import sha
from dgr_selected_ledger import Schedule,Query,export
from frozen_context_native import NativeFrozen,ExactFrozen
from broad_public_odds_pair import PairLeafModel
from remote_odds_model import RemoteOdds
from public_odds_native import score_odds
from remote_odds_native import score_rop
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from latent_role_program import Limits
class Packet:
    def __init__(self,Z,mask):
        self.Z=Z;self.cp=Z.cp;self.raw=Z.raw;self.O=self.offsets=Z.offsets;self.N=Z.N;self.mask=mask
        self.require_complete()
    @property
    def masses(self):return self.Z.queries
    def require_complete(self):
        self.Z.require_complete()
        if self.Z.events_done!=self.N or self.Z.queries_done!=self.N or self.Z.target_rows!=self.N or self.Z.selected_rows or not self.Z.full_requested:raise ValueError('actual complete heldout set+target extent')
        return self
    def bind(self,cp,raw,O):
        if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError('actual same heldout source old')
        self.Z.bind(cp,raw,O);return self
class Tape:
    def __init__(self,raw,O,base,z):
        self.raw=raw;self.O=O;self.N=len(raw);self.base=base;self.B=ExactFrozen(base)
        if z.stats['events']!=len(raw)or z.stats['docs']!=len(O)-1 or z.leaves is None:raise ValueError('actual complete heldout FNG leaf tape')
        self.leaf=memoryview(z.leaves).cast('B').toreadonly()
    def close(self):self.leaf.release()
def pair_add(x,y):return (x[0]+y[0],x[1]+y[1])
def pair_sub(x,y):return (x[0]-y[1],x[1]-y[0])
def main():
 global FAIL_PATH,FAIL_FREEZE
 p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);a=p.parse_args();t=START
 F=frozen(a.freeze);cap=as_cap(F['resources']['as_limit']);end=t+F['resources']['evaluation_seconds'];F=frozen(a.freeze,True);A=model_bytes(F);FAIL_PATH=F['paths']['score'];FAIL_FREEZE=shafile(a.freeze);raw,O,ordinals,H=admitted(F,a.freeze);N=len(raw);bits=F['resources']['tick_bits'];S=1<<bits
 if not N or not ordinals:raise ValueError('actual nonempty heldout after exact admission')
 D=A['dgr'];B=PairLeafModel.read(A['bop']);P=Physical(cap,'as');W=Work(math.inf,math.inf,remaining(end));L=Limits(cap,N+1,N+1,cap//8,8*cap,W)
 libs={k:x['path']for k,x in F['libraries'].items()};base=B.base.cp;mask=B.mask
 # One original old observer; all compared models same causal targets.
 t0=perf_counter();Q=Schedule(raw,O,(Query((mask,),(),True),),((0,N,0),),cap-P.extent(),remaining(end),physical=P,physical_limit=cap)
 Z=export(libs['dgr'],D,raw,O,Q,cap-P.extent(),remaining(end),full_targets=True,selected_targets=False,physical=P,physical_limit=cap);K=Packet(Z,mask);dgr_native=Z.receipt;export_seconds=perf_counter()-t0
 nll=Product(); t0=perf_counter()
 try:
  for i in range(N):
   if i%4096==0:remaining(end)
   nll.add(Z.pair(i))
  nll0=nll.nll(bits);raw_dgr=tuple(nll0['nll_ticks'])
  if nll0['targets']!=N or raw_dgr[1] is None:raise ValueError('actual finite complete original target score')
  product_seconds=perf_counter()-t0
  ff=NativeFrozen(libs['fng'],base,cap-P.extent(),remaining(end));z=None;T=None
  try:
   z=ff.score(raw,remaining(end),bits,offsets=O,memory=ff.memory,leaves=True)
   T=Tape(raw,O,base,z);FNG=z.stats;extra=32*N+ff.plan()['named']
   BOP=score_odds(libs['remote'],(A['bop'],),K,T,None,L,memory=cap,other_named_bytes=extra,seconds=remaining(end),bits=bits,physical_limit=cap,physical=P,route='direct')
   if not BOP['complete']:raise ValueError(('actual heldout BOP complete score',BOP['failure']))
   bp=BOP['result']['scores'][0];bg=(bp['raw_lo'],bp['raw_hi']);base_scores={'dgr':raw_dgr,'bop':pair_sub(raw_dgr,bg)}
   relative={'dgr':(0,0),'bop':bg};metrics={'bop':dict(native=BOP['result']['native'],seconds=BOP['seconds'],active=bp['active'])};added={'bop':bg}
   if 'fng'in A:base_scores['fng']=tuple(FNG['raw_ticks'])
   for name in ('rop','local_global','local_matched'):
    cp=A[name]
    if cp==A['bop']:g=(0,0);metrics[name]={'off':True}
    else:
     if not cp.startswith(b'ROP1')or RemoteOdds.read(cp).old!=A['bop']:raise ValueError('actual fixed evaluator supported nested ROP arm')
     r=score_rop(libs['remote'],cp,K,T,L,memory=cap,other_named_bytes=extra,seconds=remaining(end),bits=bits,physical_limit=cap,physical=P,output_ids=False)
     r.require_complete();p0=r.receipt['result'];g=(p0['raw_lo'],p0['raw_hi']);metrics[name]=dict(native=r.receipt['native'],seconds=r.receipt['seconds'],active=r.receipt['native']['active'])
    added[name]=g;relative[name]=pair_add(bg,g);base_scores[name]=pair_sub(raw_dgr,relative[name])
   if set(base_scores)!=set(A):raise ValueError('actual all frozen arms completed')
   scores={k:dict(cp_bytes=len(A[k]),cp_sha256=sha(A[k]),nll_ticks=l,paid_nll_ticks=tuple(x+8*len(A[k])*S for x in l),bits_per_byte_interval=tuple(x/(S*N)for x in l),paid_bits_per_byte_interval=tuple((x+8*len(A[k])*S)/(S*N)for x in l))for k,l in base_scores.items()}
   cmp={}
   for name in ('bop','local_global','local_matched','dgr'):
    if name=='bop':g=added['rop']
    elif name=='dgr':g=relative['rop']
    else:g=pair_sub(added['rop'],added[name])
    f=8*(len(A['rop'])-len(A[name]))*S
    cmp[name]=dict(raw_gain_ticks=g,paid_gain_ticks=(g[0]-f,g[1]-f),fee_ticks=f)
   rel_dgr={k:dict(raw_gain_ticks=g,paid_gain_ticks=tuple(x-8*(len(A[k])-len(D))*S for x in g),fee_ticks=8*(len(A[k])-len(D))*S)for k,g in relative.items()}
   ret=dict(schema='WT2T1',complete=True,freeze_sha256=shafile(a.freeze),source=source_identity(raw,O),admission={k:H[k]for k in H if k.endswith('_docs')or k.endswith('_bytes')},bits=bits,geometry='full-only',scores=scores,primary=cmp['bop'],rop_comparisons=cmp,relative_to_dgr=rel_dgr,native=dict(dgr=dgr_native,fng=FNG,odds=metrics),full_seconds=monotonic()-t,export_seconds=export_seconds,product_seconds=product_seconds,peak_rss_kib=rss(),scope='one frozen prospective official TEST full document geometry; no fitting, code fee once, no reasoning/finite-suffix claim')
   remaining(end);atomic_json(Path(F['paths']['score']),ret);print(json.dumps({k:ret[k]for k in ('source','scores','primary','rop_comparisons','full_seconds','peak_rss_kib')},sort_keys=True),flush=True)
  finally:
   if T is not None:T.close()
   if z is not None:z.close()
   ff.close()
 finally:Z.close()
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if FAIL_PATH is not None and not Path(FAIL_PATH).exists():
   atomic_json(Path(FAIL_PATH),dict(schema='WT2T1',complete=False,freeze_sha256=FAIL_FREEZE,status='opened_test_evaluation_incomplete_no_retry',error_type=type(e).__name__,full_seconds=monotonic()-START,peak_rss_kib=rss()))
  raise
