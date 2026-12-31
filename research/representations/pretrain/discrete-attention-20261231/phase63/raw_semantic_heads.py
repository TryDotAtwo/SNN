"""Learn candidate operations from literal continuations at causal raw
contexts. No supplied output label, field-span or semantic target file.
Surrogate overlap targets propose; complete renewal likelihood decides."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from time import perf_counter
import base64,json,hashlib,sys,resource
from raw_semantic_context import ContextModel
from graphlog_assay import path_stats,features
from raw_graph_controls import RawBag,RawLookup,feat_key,desc_key
from binary_composition_learning import Model,normalize
from raw_graph_role_fit import fit_reserved
from grouped_composition_learner import exact_laws
from weighted_composition_chart import Weighted,WeightedRules
from weighted_composition_fit import fit as fit_weighted
from raw_record_schema import field
from raw_lexical_odds import put

def read_contexts(p):
 dec=lambda s:base64.b64decode(s)
 return [(q['i'],[(dec(a),dec(b),dec(l))for a,b,l in q['edges']],dec(q['a']),dec(q['b']))for q in map(json.loads,Path(p).read_text().splitlines())]
def prepare(raw,E,C):
 S=tuple(sorted({l for i,e,a,b in E for u,v,l in e}));sid={s:i for i,s in enumerate(S)};Z=[];dep=Counter()
 cap=max(1,int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2//max(1,len(E)))
 for i,e,a,b in E:
  G=tuple((u,v,sid[l])for u,v,l in e);L,_,one,pair,d=path_stats(G,a,b,cap);dep[str(L) if d else 'no_path_or_cap']+=1
  if d:Z.append((i,d,feat_key(features(G,L,pair),S)))
 # Learned literal continuation spelling proposals from source delimiters;
 # no new answer wrappers taken from prior supervised output role.
 D={b''}
 for w in (C.role.S.s,C.role.S.t,C.role.Q.t,C.role.Q.d):
  D.update(w[:k]for k in range(1,len(w)+1))
 R=[]
 for s in sorted(D):
  A=[w+s for w in S];m=Counter();total=0;matches=0;targets=[]
  for i,d,f in Z:
   cand=[j for j,w in enumerate(A)if raw.startswith(w,i)]
   j=max(cand,key=lambda j:(len(A[j]),-j))if cand else None
   targets.append(j)
   if j is not None:m[i]+=1;total+=len(A[j]);matches+=1
  R.append((len(m),total,-len(field(s)),s,A,targets,matches))
 # Maximum literal coverage then total observed matched bytes and code.
 # Other spellings unresolved except bare if selected differs; not global.
 best=max(R,key=lambda r:r[:3]);s,A,targets=best[3:6]
 return S,Z,dep,s,A,targets,[dict(suffix_hex=r[3].hex(),unique_matches=r[0],matched_bytes=r[1],matches=r[6])for r in R]

def model_code(C,head,suffix,gate):
 a,b=gate;return b'SEM1'+field(C.pack())+field(suffix)+field(head)+put(a)+put(b)

def main(raw,context_cp,contexts,out,allowance):
 t=perf_counter();allowance=float(allowance);x=Path(raw).read_bytes();C=ContextModel.read(Path(context_cp).read_bytes());E=read_contexts(contexts)
 S,Z,depth,suff,A,Y,R=prepare(x,E,C);N=len(Y);assert len(S)>1
 counts=[0]*len(S);D=defaultdict(lambda:[0]*len(S));B=[Counter()for _ in S];L=defaultdict(lambda:[0]*len(S));n=0
 for (i,d,f),j in zip(Z,Y):
  if j is None:continue
  n+=1;counts[j]+=1;D[d][j]+=1;L[desc_key(d,S)][j]+=1;B[j].update(f)
 D={d:tuple(v)for d,v in D.items()};M=Model(S,normalize([2*n+1 for n in counts]),{})
 result=dict(scope='raw-only literal continuation matches as fitting proposals, no supplied output or position; proper full likelihood separate',contexts=len(Z),depth=dict(depth),symbols=len(S),matched=n,distinct_descriptors=len(D),literal_suffix_menu=R,selected_suffix_hex=suff.hex(),source_context_bytes=len(C.pack()))
 # Save graph-independent prior (BCA2 rowless head evaluated as prior,
 # distinct from compositional rowless normalized root) plus lexical bag
 # and lookup comparators, all use same prefix opportunities.
 O=Path(out+'_prior.bin');O.write_bytes(M.wire());Lk=RawLookup(A,counts,L);Bg=RawBag(A,counts,B)
 Path(out+'_lookup.bin').write_bytes(Lk.wire());Path(out+'_bag.bin').write_bytes(Bg.wire())
 # Exact unweighted operations on inferred raw matches, not supervised
 # gold, then weighted same-length derivation model. This conditional
 # likelihood is proposal only; raw exact scorer can reject.
 s=perf_counter();U,Pu,u=fit_reserved(M,D,A,n,s+allowance)
 if Pu is None:U,Pu=M,exact_laws(M,D)[0]
 Path(out+'_unweighted.bin').write_bytes(U.wire());result['unweighted']=u;result['unweighted_bytes']=len(U.wire());result['unweighted_seconds']=perf_counter()-s
 s=perf_counter();W,Pw,w=fit_weighted(Weighted(U,{}),D,A,n,allowance)
 if Pw is None:W=Weighted(U,{})
 Path(out+'_weighted.bin').write_bytes(W.wire());result['weighted']=w;result['weighted_bytes']=len(W.wire());result['weighted_seconds']=perf_counter()-s
 result['seconds']=perf_counter()-t;result['raw_sha']=hashlib.sha256(x).hexdigest()
 Path(out+'_result.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items()if k not in ('unweighted','weighted','literal_suffix_menu')})
if __name__=='__main__':main(*sys.argv[1:])
