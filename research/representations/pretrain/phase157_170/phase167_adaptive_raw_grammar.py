"""Prequential proper raw grammar, deterministic post-field adaptation.
Canonical parse used ONLY after complete raw field was emitted, so no
lookahead. Actual likelihood sums all latent paths as in Gen.
"""
import sys,json,base64,resource
from pathlib import Path
from time import perf_counter
from collections import Counter
from fractions import Fraction as F
from decimal import ROUND_FLOOR,ROUND_CEILING
from phase165_joint_raw_grammar import Gen,blob,factors
from raw_typed_grammar import Grammar
from big_factor_log_intervals import bounded

class Adaptive(Gen):
    def __init__(self,G):
        super().__init__(G,tuple(([1]*len(G.templates),[1]*(1+len(A)))for A in (G.source_delims,G.query_delims)),());self.counts=Counter()
    def update(self,w,j):
        R=[(list(t),list(d))for t,d in self.rows];t,d=R[j]
        for b,k in self.G.blocks(w,bool(j)):
            i,V=self.G.parse(b);t[i]+=1;d[k]+=1
            for a in V:
                self.counts[a]+=1;self.total+=1;p=self.trie
                for ch in a:p=p.setdefault(ch,{})
                p[-1]=self.counts[a]
        self.rows=tuple((tuple(t),tuple(d))for t,d in R);self.atoms=tuple(self.counts.items())
    def initial_wire(self):return b'JAG1'+blob(self.G.wire())
    def frozen(self):return Gen(self.G,self.rows,self.counts.items())

def run(I,G,seconds):
 t=perf_counter();prec=(sum(len(a)+len(b)for a,b in I)*128).bit_length();M=Adaptive(G);X=Counter();Y=Counter();n=0
 for a,b in I:
  if perf_counter()-t>seconds:break
  for i,w in enumerate((a,b)):
   A=M.matches(w);lo=M.prob(w,i,prec,ROUND_FLOOR,A);hi=M.prob(w,i,prec,ROUND_CEILING,A);assert 0<lo<=hi<=1;factors(X,hi,-1);factors(Y,lo,-1);M.update(w,i)
  n+=1
 l=bounded(X.items(),F(1,128))[0];h=bounded(Y.items(),F(1,128))[1];fee=8*len(M.initial_wire());frozen=M.frozen();z=frozen.wire();assert Gen.read(z).wire()==z
 R=dict(scope='TRAIN input only, actual normalized marginal prequential grammar with deterministic after-field update; no answer/test',frames=n,raw_NLL=[float(l),float(h)],paid_initial_NLL=[float(l)+fee,float(h)+fee],initial_bytes=len(M.initial_wire()),final_frozen_bytes=len(z),final_atoms=len(frozen.atoms),complete=n==len(I),seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return R,z
if __name__=='__main__':
 I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));G=Grammar.read(Path(sys.argv[2]).read_bytes());R,z=run(I,G,float(sys.argv[3]));Path('phase167_adaptive_raw_grammar.json').write_text(json.dumps(R,indent=2));Path('phase167_adaptive_raw_grammar.private.bin').write_bytes(z);print(json.dumps(R))
