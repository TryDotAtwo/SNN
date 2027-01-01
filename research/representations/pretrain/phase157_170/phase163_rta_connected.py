"""Actual connected raw typed program pilot: exact all-use candidate score.
Select paid score as authority, raw diagnostic never accepted by itself.
No gold internal labels; one neutral seed and streamed linked proposals.
"""
import sys,json,time,resource
from pathlib import Path
from collections import Counter
from itertools import chain
from raw_lexical_odds import read_frames
from raw_typed_grammar import Scheme,Grammar
from raw_typed_answer import AnswerStats,AnswerRow,Bare,Model,verify,build_trace,code_floor
from rta_all_use import Epoch,ContrastProposals
from predictive_state_operations import Work,Refused

def decode(c):return Bare.read(c)if c.startswith(b'RAB1')else Model.read(c)
def main(inp,ans,gram,seconds,records):
 t=time.perf_counter();end=t+seconds;I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));A=tuple(sorted(set(Y)));b=(len(X)*128).bit_length()+1;s=1<<b;W=Work(sys.maxsize,records,seconds);H=AnswerStats(tuple(sorted(Counter(Y).items())),b);base=Bare(A,AnswerRow.counts(H,A));Z=verify(base,X,b,W);L=Z['raw'][0]-8*len(base.wire())*s;U=Z['raw'][1]-8*len(base.wire())*s
 n=max(len(x)+len(q)for x,q,y in X);G=Grammar.read(Path(gram).read_bytes());S=Scheme(G,3,3*n+1,n,0);T,AA,report=build_trace(X,S,W,b,records);assert AA==A;E=Epoch(T,S,(2,2,2),A,b,W,records)
 seed=E.wire();R=verify(decode(seed),X,b,W);assert max(E.raw[0],R['raw'][0])<=min(E.raw[1],R['raw'][1]);best=(R['raw'][0]-8*len(seed)*s,seed,R['raw']);best_raw=(R['raw'][0],seed,R['raw']);stat=Counter();complete=True
 try:
  P=ContrastProposals(E,records)
  for J in chain(E.edits(),P.offers()):
   stat['offered']+=1;D=E.trial(J);stat['dirty_effects']+=D.dirty_effects;stat['changed_calls']+=D.changed_calls
   # For active code actual lower floor, raw-best diagnostic and
   # paid-best comparison. No acceptance based on heuristic ranking.
   if D.raw[1]<=best_raw[0] and D.raw[1]-8*min(len(base.wire()),code_floor(S,A,True))*s<=best[0]:continue
   c=E.wire(D);stat['priced']+=1;p=D.raw[0]-8*len(c)*s
   if D.raw[0]>best_raw[0]:best_raw=(D.raw[0],c,D.raw);stat['raw_records']+=1
   if p>best[0]:best=(p,c,D.raw);stat['paid_records']+=1
 except (Refused,MemoryError,RecursionError)as e:complete=False;reason=str(e)
 # Only exact candidate CP round-trip and whole replay counts as result.
 W2=Work(sys.maxsize,records,30);M=verify(decode(best[1]),X,b,W2);N=verify(decode(best_raw[1]),X,b,W2);assert max(best[2][0],M['raw'][0])<=min(best[2][1],M['raw'][1]);assert max(best_raw[2][0],N['raw'][0])<=min(best_raw[2][1],N['raw'][1]);
 def info(z,c):return dict(bytes=len(c),hits=z['hits'],raw_NLL=[-z['raw'][1]/s,-z['raw'][0]/s],paid_gain_vs_bare=[(z['raw'][0]-8*len(c)*s-U)/s,(z['raw'][1]-8*len(c)*s-L)/s])
 R=dict(scope='actual TRAIN connected anonymous typed binary program proposals; no heldout',trace=report,seed=info(R,seed),best_paid=info(M,best[1]),best_raw_diagnostic=info(N,best_raw[1]),complete_offered=complete,reason=None if complete else reason,stats=dict(stat),work=W.n,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase163_connected_bestpaid.private.bin').write_bytes(best[1]);Path('phase163_connected_bestraw.private.bin').write_bytes(best_raw[1]);return R
if __name__=='__main__':
 R=main(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]));Path('phase163_connected.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
