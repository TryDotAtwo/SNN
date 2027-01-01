"""Exact free-row relaxation of actual anonymous term source graph.
Known finite registered grammar, no gold intermediate type labels. Repeated
identical source term+terminal signature groups indivisible under ANY
finite deterministic typed table; free readout ignores all other ties.
"""
import sys,json,time,resource
from pathlib import Path
from collections import Counter
from raw_lexical_odds import read_frames
from raw_typed_grammar import Grammar,Scheme
from raw_typed_answer import AnswerStats,AnswerRow,Bare,build_trace,verify,code_floor
from predictive_state_operations import Work,Refused

def run(inp,ans,paths,seconds,records):
 t=time.perf_counter();end=t+seconds;I,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));A=tuple(sorted(set(Y)));bits=(len(X)*128).bit_length()+1;scale=1<<bits;z=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(z,A));V=verify(B,X,bits,Work(sys.maxsize,records,seconds));base=(V['raw'][0]-8*len(B.wire())*scale,V['raw'][1]-8*len(B.wire())*scale);cap=-base[0]//(8*scale);n=max(len(s)+len(q)for s,q,y in X);out=[]
 for p in paths:
  G=Grammar.read(Path(p).read_bytes())
  for mode in (3,2,1,0):
   if time.perf_counter()>=end:break
   S=Scheme(G,mode,3*n+1,n,0);f=code_floor(S,A,True)
   if f>cap:out.append(dict(path=p,mode=mode,floor=f,excluded='perfect raw law cannot pay active code'));continue
   W=Work(sys.maxsize,records,max(0.001,end-time.perf_counter()));tt=time.perf_counter()
   try:
    T,AA,R=build_trace(X,S,W,bits,records);D={}
    for c in T.calls:
      k=(c.signature,c.op,c.args);D[k]=D[k]+c.moments if k in D else c.moments
    U=sum(q.upper(None,bits)for q in D.values());r=U-8*f*scale
    out.append(dict(path=p,mode=mode,floor=f,trace=R,unique_rows=len(D),max_raw_upper_bits=U/scale,paid_upper_vs_bare_lower_bits=(r-base[0])/scale,exclude_active=r<=base[0],seconds=time.perf_counter()-tt,source_public=len(T.atoms)-len(T.effects),Nterms=len(T.effects),work=W.n))
   except (Refused,MemoryError,RecursionError)as e:out.append(dict(path=p,mode=mode,floor=f,deferred=str(e),seconds=time.perf_counter()-tt))
  if time.perf_counter()>=end:break
 return dict(scope='actual TRAIN fixed offered grammar/program structural upper, no heldout',records=out,baseline_paid=[v/scale for v in base],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 R=run(sys.argv[1],sys.argv[2],sys.argv[5:],float(sys.argv[3]),int(sys.argv[4]));Path('phase162_rta_term_upper.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
