import json,os,base64,hashlib,math,time
import gap_prototypes as G
from affix_edges import baserows
from lexical_edges import var
def run(ds,ee,a,r):
 b=baserows(ds);t=time.perf_counter();E=G.events(ds,b,a,r);raw,words,pi,rho,W,k,gg,L=E;ng=sum(map(len,raw));g=sum(h for d in raw for _,h,_,_ in d);stride=max(1,round(ng/(g+len(ds))))
 # Charge explicit literal dictionary (complete word bytes plus multiplicity), though shared across all three models and not needed for baseline.
 dictbytes=3+1+len(var(len(words)))+sum(len(var(len(w)))+len(w)+len(var(int(L[w]))) for w in words)
 F=G.events(ee,b,a,r,L,k) if ee else None
 diag={'vocab':len(words),'train_docs':len(ds),'eval_docs':len(ee),'lex_gate':k,'lexicon_wire_bytes':dictbytes,'train_lex_gain':gg,'eval_lex_gain':F[-2] if F else None,'stride':stride,'modes':{}}
 for mode in ('mentions','document','stride'):
  best,z=G.fitmode(E,mode,stride);z['best']=best
  if F:
   z['eval_gain_nats'],edge=G.evalmode(F,best);z['observed_edges']=len(edge)
  diag['modes'][mode]=z
 diag['seconds']=time.perf_counter()-t
 return diag
