"""Source-derived candidate nested lossless raw role lenses.
The outer grammar is fixed and paid. Child proposals use arbitrary-arity
consensus anchors, all observed role types. Actual source-description
cost only, not predictive likelihood or semantic quality. Private wire
retains exact anchors; public output has only counts. No answer fields.
"""
from recovered_source_base import fields,u
from recovered_point_template_proposal import consensus,template_wire,match,bloblen
from raw_typed_grammar import Grammar
from collections import Counter,defaultdict
from pathlib import Path
import json,sys,time,resource

def run(G,I):
 t=time.monotonic();C=defaultdict(Counter);E=[]
 for a,b in I:
  A=[]
  for j,w in enumerate((a,b)):
   for z,d in G.blocks(w,bool(j)):
    i,V=G.parse(z)
    for k,v in enumerate(V):
     # Type derived from actual grammar production and capture index;
     # field retained in source event, not as a semantic label.
     if v:C[i,k][v]+=1;A.append(((i,k),v,j))
  E.append(A)
 R=[];proposals=0;groups=0
 for role,H in C.items():
  S={};N=Counter()
  for w,n in H.items():
   W=tuple(w)
   for p,y in enumerate(W):
    key=(len(W),p,y);N[key]+=n
    S[key]=W if key not in S else tuple(a if a==b else None for a,b in zip(S[key],W,strict=True))
  groups+=len(S);T={consensus(A) for key,A in S.items() if N[key]>1};T={A for A in T if len(A)>1 and any(A) and all(A[1:-1])};proposals+=len(T)
  for A in T:
   # Child presence bit represented by a byte in the proposal codec.
   # All rows of this role pay flag even on fallback. Candidate wire
   # includes exact roles and anchor lengths, not free latent labels.
   cp=u(role[0])+u(role[1])+u(len(template_wire(A)))+template_wire(A)
   matches={};count=0;gain=-len(cp)-sum(H.values())
   for w,n in H.items():
    V=match(A,w)
    if V is None:continue
    k=bloblen(w)-sum(map(bloblen,V))
    if k>0:matches[w]=V;count+=n;gain+=n*k
   if gain>0:R.append((gain,role,cp,A,matches,count))
 R.sort(key=lambda r:(-r[0],r[2]));best_by_role={}
 for r in R:best_by_role.setdefault(r[1],r)
 # Distinguish repeat at original parent vs earlier child; roles are
 # source-derived but actual equality remains raw byte equality.
 A0={k:r[3] for k,r in best_by_role.items()};N=Counter();glob=defaultdict(set)
 for seq in E:
  O=defaultdict(set);X=defaultdict(set)
  for role,w,j in seq:
   A=A0.get(role);V=match(A,w) if A is not None else None
   if V is not None:
    N['matched_source_or_query']+=1;N['parent_seen_in_frame']+=w in O[role];N['parent_seen_other_role_in_frame']+=any(w in S for r,S in O.items() if r!=role);N['parent_with_prior_other_role_child_in_frame']+=any(v in S for k,v in enumerate(V) for r,S in X.items() if r!=(role,k))
    for k,v in enumerate(V):
     N['child_occurrences']+=1;N['child_seen_same_role_in_frame']+=v in X[role,k];N['child_seen_other_role_in_frame']+=any(v in S for r,S in X.items() if r!=(role,k));N['child_seen_other_role_global_prior']+=any(v in S for r,S in glob.items() if r!=(role,k));X[role,k].add(v);glob[role,k].add(v)
   O[role].add(w)
 pub=dict(scope='actual TRAIN input-only typed parent captures, complete length/byte consensus child proposal; descriptor gains only, not proper likelihood. No gold answer or frozen test.',frames=len(E),actual_outer_grammar_bytes=len(G.wire()),parent_roles=len(C),parent_occurrences=sum(sum(x.values())for x in C.values()),parent_distinct_sum=sum(len(x)for x in C.values()),consensus_groups=groups,candidates=proposals,positive_candidates=len(R),positive_parent_roles=len(best_by_role),best_desc_gain_bytes=R[0][0] if R else None,best_arity=len(R[0][3])-1 if R else None,independent_role_desc_gain_sum=sum(r[0]for r in best_by_role.values()),role_rows=[dict(role=list(r[1]),gain=r[0],child_arity=len(r[3])-1,wire_bytes=len(r[2]),positive_match_count=r[5],distinct_positive=len(r[4]))for r in best_by_role.values()],causal_reuse=dict(N),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return pub, [dict(role=list(r[1]),anchors=[x.hex()for x in r[3]])for r in best_by_role.values()]
if __name__=='__main__':
 G=Grammar.read(Path(sys.argv[1]).read_bytes());pub,prv=run(G,fields());Path(sys.argv[2]+'.json').write_text(json.dumps(pub,indent=2));Path(sys.argv[2]+'.private.json').write_text(json.dumps(prv));print(json.dumps(pub))
