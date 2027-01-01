"""Actual raw TRAIN conditional typed program learning. No test/hidden tags.
Direct dirty all-use plus source conflict-induced linked discrete edits.
Work limits derive from caller wall/record/AS resources; unresolved explicit.
"""
from pathlib import Path
import sys,glob,json,time,resource,hashlib
from itertools import chain
from collections import Counter
from fractions import Fraction
from raw_lexical_odds import read_frames
from raw_typed_grammar import Grammar,Scheme
from raw_typed_answer import AnswerStats,AnswerRow,Bare,Model,build_trace,verify,code_floor
from rta_all_use import Epoch,fit_epoch,ContrastProposals
from weak_answer_witness import Replay
from predictive_state_operations import Work,Refused

def decode(cp):return Bare.read(cp)if cp.startswith(b'RAB1')else Model.read(cp)

def run(inp,ans,grammars,sec,records):
    t=time.perf_counter();end=t+sec;I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));bits=(len(X)*128).bit_length()+1;scale=1<<bits
    A=tuple(sorted(set(Y)));S=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(S,A));W=Work(sys.maxsize,records,max(1,end-time.perf_counter()));base=verify(B,X,bits,W);basefee=8*len(B.wire())*scale;lo,hi=base['raw'];LB=lo-basefee;UB=hi-basefee;best=LB;cpmax=(-LB)//(8*scale);source_token=hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest();old_token='absolute proper stopped answer law';res=[];winner=B.wire();nbytes=max(len(s)+len(q)for s,q,y in X)
    # Serialized structural caps come from the full observed byte budget:
    # no more than one nonempty block/capture per byte, each elimination
    # consumes at least one variable and at most one join per removed factor.
    # Unseen larger inputs use explicit query-only fallback, not silent loss.
    maxnodes=3*nbytes+1;maxscope=nbytes
    for gpath in grammars:
      G=Grammar.read(Path(gpath).read_bytes())
      for mode in (3,2,1,0):
        if time.perf_counter()>=end:break
        S=Scheme(G,mode,maxnodes,maxscope,0);floor=code_floor(S,A,True)
        if floor>cpmax:res.append(dict(grammar=gpath,mode=mode,active_floor=floor,status='active perfect-law excluded'));continue
        # Split available wall equally among as-yet modes of this grammar,
        # then reuse actual unspent remainder. This is a budgeted probe only.
        W=Work(sys.maxsize,records,max(0.001,(end-time.perf_counter())/(4-(3-mode if mode in (3,2,1,0) else 0))))
        tt=time.perf_counter()
        try:
          T,A0,report=build_trace(X,S,W,bits,records);assert A0==A
          # Binary carriers are the minimum nontrivial actual finite types;
          # no conclusion about larger or more expressive typed algebras.
          E=Epoch(T,S,(2,2,2),A,bits,W,records);seed=E.wire();z=verify(decode(seed),X,bits,W);fee=8*len(seed)*scale;seedpaid=(z['raw'][0]-fee,z['raw'][1]-fee)
          if seedpaid[0]>best:best=seedpaid[0];winner=seed;UB=seedpaid[1]
          def replay(c):
              q=verify(decode(c),X,bits,W);return Replay(c,source_token,old_token,bits,len(X),tuple(q['raw']),True)
          new,stats=fit_epoch(E,0,source_token,old_token,max(best,UB),replay,offers=chain(E.edits(),ContrastProposals(E,records).offers()),physical=cpmax)
          if new is not None and new.paid[0]>best:best=new.paid[0];UB=new.paid[1];winner=new.cp
          res.append(dict(grammar=gpath,mode=mode,active_floor=floor,status='fit',trace=report,seed_bytes=len(seed),seed_paid=[v/scale for v in seedpaid],seed_hits=z['hits'],stats=stats,elapsed=time.perf_counter()-tt,work=W.n))
        except (Refused,MemoryError,RecursionError)as e:res.append(dict(grammar=gpath,mode=mode,active_floor=floor,status='deferred',reason=str(e),elapsed=time.perf_counter()-tt,work=W.n))
      if time.perf_counter()>=end:break
    W=Work(sys.maxsize,records,60);z=verify(decode(winner),X,bits,W);fee=8*len(winner)*scale;out=dict(scope='TRAIN opaque source conditional answer law, finite binary typed carrier proposals, no heldout',baseline_bytes=base['bytes'],baseline_hits=base['hits'],baseline_NLL=[-hi/scale,-lo/scale],baseline_paid=[(lo-basefee)/scale,(hi-basefee)/scale],physical_cpmax=cpmax,final_bytes=len(winner),final_hits=z['hits'],final_NLL=[-z['raw'][1]/scale,-z['raw'][0]/scale],final_paid=[(z['raw'][0]-fee)/scale,(z['raw'][1]-fee)/scale],gain_directed=[(z['raw'][0]-fee-(hi-basefee))/scale,(z['raw'][1]-fee-(lo-basefee))/scale],results=res,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out,winner
if __name__=='__main__':
    R,z=run(sys.argv[1],sys.argv[2],sys.argv[5:],float(sys.argv[3]),int(sys.argv[4]));Path('phase161_rta_train.json').write_text(json.dumps(R,indent=2));Path('phase161_rta_train.private.bin').write_bytes(z);print(json.dumps({k:v for k,v in R.items()if k!='results'}))
