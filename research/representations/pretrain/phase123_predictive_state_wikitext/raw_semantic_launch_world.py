"""Portable raw semantic emitter head and compiled observed-likelihood
launch tables. Only context recognized from observed prefix; future tape is
used solely to evaluate matching complete / censored events."""
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as F
import struct,json,hashlib,sys
from raw_semantic_heads import read_contexts,prepare
from raw_semantic_context import ContextModel
from raw_graph_controls import RawBag,RawLookup,desc_key
from binary_composition_learning import Model,decode,normalize
from weighted_composition_chart import Weighted,WeightedRules
from weighted_success_composition import WSC,WSCChart
from grouped_composition_learner import exact_laws
from weighted_grammar_codec import enc
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get
KINDS={'prior':0,'rowless':1,'unweighted':2,'weighted':3,'bag':4,'lookup':5,'weighted_success':6}
def pack(C,suffix,kind,head,a,b,base_cp):
 return b'SMP1'+field(base_cp)+field(C.pack())+field(suffix)+bytes([KINDS[kind]])+field(head)+put(a)+put(b)

def launch_rows(raw,Z,A,Q):
 # Repeated contexts at same position form a proper uniform mixture
 # among admitted contexts. No choice based on actually observed match.
 R=defaultdict(list)
 for (i,d,f),p in zip(Z,Q):R[i].append(p)
 out=[]
 for i,P in sorted(R.items()):
  q=[sum(z[j]for z in P)/len(P)for j in range(len(A))];assert sum(q)==1
  T=Counter()
  for w,m in zip(A,q):
   k=min(len(w),len(raw)-i)
   if k and m and raw[i:i+k]==w[:k]:T[(k,int(k<len(w)))]+=m
  assert sum(T.values())<=1;out.append((i,T))
 return out

def wire(R,oracle=False):
 z=bytearray(b'NSL1'+struct.pack('<Q',len(R)))
 for i,T in R:
  z+=struct.pack('<QI',i,len(T))
  for (k,c),p in sorted(T.items()):
   z+=struct.pack('<IB',k,c)+enc(F(1)if oracle else p)
 return bytes(z)

def main(raw,context_cp,contexts,headprefix,out,mode,basefile):
 x=Path(raw).read_bytes();ctx=ContextModel.read(Path(context_cp).read_bytes());E=read_contexts(contexts)
 S,Z,dep,s,A,Y,menu=prepare(x,E,ctx);counts=[0]*len(S)
 for j in Y:
  if j is not None:counts[j]+=1
 M=Model(S,normalize([2*n+1 for n in counts]),{});res=dict(scope='FIT raw matching evaluator, no label boundaries; proper active position mixture',raw_sha=hashlib.sha256(x).hexdigest(),contexts=len(Z),unique_onsets=len({i for i,d,f in Z}),selected_suffix_hex=s.hex(),symbols=len(S),arms={})
 base_cp=Path(basefile).read_bytes()
 def add(name,head,Q,kind=None):
  kind=kind or name;R=launch_rows(x,Z,A,Q);w=wire(R);p=Path(out+'_'+name+'.nsl');p.write_bytes(w)
  z=pack(ctx,s,kind,head,1,1,base_cp);res['arms'][name]=dict(head_bytes=len(head),checkpoint_bytes_gate1=len(z),delta_bytes_gate1=len(z)-len(base_cp),table_bytes=len(w),active=len(R),nonempty_matches=sum(bool(T)for i,T in R),events=sum(len(T)for i,T in R),table_sha=hashlib.sha256(w).hexdigest())
  Path(out+'_'+name+'.head').write_bytes(head)
  return R
 Q=[M.base]*len(Z);r=add('prior',M.wire(),Q);Path(out+'_oracle.nsl').write_bytes(wire(r,True))
 if mode=='all':
  D={d:tuple([1]*len(S))for i,d,f in Z}
  p,_=exact_laws(M,D);add('rowless',M.wire(),[p[d]for i,d,f in Z])
  U=decode(Path(headprefix+'_unweighted.bin').read_bytes());assert U.symbols==S;p,_=exact_laws(U,D);add('unweighted',U.wire(),[p[d]for i,d,f in Z])
  W=Weighted.read(Path(headprefix+'_weighted.bin').read_bytes());assert W.model.symbols==S;p=WeightedRules(W).laws(D);add('weighted',W.wire(),[p[d]for i,d,f in Z])
  B=RawBag.read(Path(headprefix+'_bag.bin').read_bytes());assert B.Y==tuple(A);add('bag',B.wire(),[B.predict(f)for i,d,f in Z])
  L=RawLookup.read(Path(headprefix+'_lookup.bin').read_bytes());assert L.Y==tuple(A);add('lookup',L.wire(),[L.predict(desc_key(d,S))for i,d,f in Z])
  q=Path(headprefix+'_weighted_success.bin')
  if q.exists():
   X=WSC.read(q.read_bytes());assert X.W.model.symbols==S;p=WSCChart(X).laws(D);add('weighted_success',X.wire(),[p[d][0]for i,d,f in Z])
 Path(out+'_meta.json').write_text(json.dumps(res,indent=2));print(res)
if __name__=='__main__':main(*sys.argv[1:])
