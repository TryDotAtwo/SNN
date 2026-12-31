"""Source-only nested literal proposal generator for raw repeated records.
No JSON parsing, known bracket symbols, supplied record or answer positions.
Balanced opener/closer hypotheses from raw occurrence counts; arbitrary
tuple delimiter, source rank/roles and causal prior-field query selectors.
Only a proposal family, not globally exhaustive raw schema induction."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from itertools import permutations
from time import perf_counter
from pathlib import Path
from raw_record_schema import Schema,field,score,encode,decode
from raw_graph_role_fit import Role
from causal_schema_rpr import Program,Rule,Pattern
from raw_semantic_context import ContextModel,fast_contexts
import json,hashlib,sys,resource
@dataclass
class Node:
 a:int
 b:int=0
 parent:int=-1
 children:list=None
 def __post_init__(self):
  if self.children is None:self.children=[]
def balanced(raw,deadline):
 P=defaultdict(list)
 for i,x in enumerate(raw):P[x].append(i)
 N=defaultdict(list)
 for a,v in P.items():N[len(v)].append(a)
 for count,S in sorted(N.items(),reverse=True):
  if perf_counter()>=deadline:return
  for a,b in permutations(sorted(S),2):
   if perf_counter()>=deadline:return
   O=P[a];C=P[b];nodes=[Node(-1,len(raw),-1,[])];stack=[0];i=j=0;valid=True
   while i<len(O) or j<len(C):
    if j==len(C)or(i<len(O)and O[i]<C[j]):
     k=len(nodes);nodes.append(Node(O[i],0,stack[-1]));nodes[stack[-1]].children.append(k);stack.append(k);i+=1
    else:
     if len(stack)==1:valid=False;break
     k=stack.pop();nodes[k].b=C[j]+1;j+=1
   if valid and len(stack)==1:
    yield bytes([a]),bytes([b]),nodes

def frame_groups(raw,h,t,N,deadline):
 G=defaultdict(list);records=0
 for parent in N:
  if perf_counter()>=deadline:return G,False,records
  for i,j in zip(parent.children,parent.children[1:]):
   x,y=N[i],N[j]
   if not x.children or y.children:continue
   R=[N[k]for k in x.children]
   if any(r.children for r in R):continue
   # Infer exact frame and repeated row separator literals from raw
   # spans. Source grammar needs multiple rows to witness outer literal;
   # singleton frames are valid later via the learned schema.
   if len(R)<2:continue
   H=raw[x.a:R[0].a+len(h)];T=raw[R[-1].b-len(t):x.b]
   sep={raw[a.b-len(t):b.a+len(h)]for a,b in zip(R,R[1:])}
   if len(sep)!=1:continue
   S=next(iter(sep));body=[raw[r.a+len(h):r.b-len(t)]for r in R]
   inner=Counter(body[0]);common=set(inner)
   for w in body[1:]:
    C=Counter(w);common={c for c in common if C[c]==inner[c]}
   Q=raw[y.a+len(h):y.b-len(t)];gap=raw[x.b:y.a];records+=1
   for d in sorted(common):
    m=inner[d]+1
    if m<3:continue # declared generic graph edge record minimum arity
    d=bytes([d]);schema=Schema(H,T,S,d,m);rows=tuple(tuple(z.split(d))for z in body)
    if schema.split(raw[x.a:x.b])!=list(rows):continue
    for qd,k0 in sorted(Counter(Q).items()):
     if k0<2:continue # two completed argument fields possible
     qd=bytes([qd]);v=tuple(Q.split(qd));p=y.a+len(h)
     for k in range(2,len(v)):
      p0=p+sum(len(a)+1 for a in v[:k])
      # Proposal from observed raw completed fields only; not gold
      # final-answer designation. Any causal prefix count offered.
      key=(schema.pack(),h,t,qd,k,gap)
      G[key].append((p0,rows,v[:k],raw[x.a:x.b]))
 return G,True,records
def role_support(E,m,k,deadline):
 # Source-visible literal reachability only. Each candidate can be
 # chosen without inspecting bytes after onset. All roles offered;
 # full raw objective remains separate.
 best=None;exam=0;upper_skips=0
 for u,v in permutations(range(m),2):
  for a,b in permutations(range(k),2):
   # Exact necessary endpoint witness; not raw semantic likelihood bound.
   elig=[]
   for i,rows,args,src in E:
    A,B=args[a],args[b]
    if A!=B and any(r[u]==A for r in rows)and any(r[v]==B for r in rows):elig.append((i,rows,A,B))
   if best and len(elig)<best[0]:upper_skips+=1;continue
   for r in range(m):
    if r in (u,v):continue
    if perf_counter()>=deadline:return best,exam,upper_skips,False
    cnt=0
    for i,rows,A,B in elig:
     adj=defaultdict(list)
     for x in rows:adj[x[u]].append(x[v])
     seen={A};q=[A]
     for x in q:
      for y in adj[x]:
       if y not in seen:seen.add(y);q.append(y)
     cnt+=B in seen
    exam+=1;role=(u,v,r,a,b)
    if best is None or cnt>best[0]or cnt==best[0]and role<best[1]:best=(cnt,role)
 return best,exam,upper_skips,True

def main(rawfile,out,seconds):
 t0=perf_counter();end=t0+float(seconds);raw=Path(rawfile).read_bytes();rows=[];groups=defaultdict(list);frames=0;complete=True
 for h,t,N in balanced(raw,end):
  d,ok,n=frame_groups(raw,h,t,N,end);frames+=1
  rows.append(dict(opener_hex=h.hex(),closer_hex=t.hex(),nodes=len(N)-1,adjacent_frame_pairs=n,structural_groups=len(d),complete=ok))
  for key,E in d.items():groups[key].extend(E)
  if not ok:complete=False;break
 if perf_counter()>=end:complete=False
 # Known source opportunity count is an upper on source path coverage.
 # This is a source proposal rank only; lower coverage could win raw
 # likelihood, no global raw prune. Ties by actual physical schema bytes.
 O=[];best=None;support=[]
 for key,E in sorted(groups.items(),key=lambda x:(-len(x[1]),sum(len(y)if isinstance(y,bytes)else 1 for y in x[0]),x[0])):
  if perf_counter()>=end:complete=False;break
  if best and len(E)<best[0][0]:break
  sw,h,t,qd,k,gap=key;S=Schema.read(sw);Q=Schema(h,t,b'',qd,k)
  d,n,sk,ok=role_support(E,S.m,k,end)
  rec=dict(source_schema_hex=sw.hex(),query_head_hex=h.hex(),query_delim_hex=qd.hex(),query_count=k,gap_hex=gap.hex(),source_opportunities=len(E),roles_examined=n,source_membership_upper_skips=sk,role_search_complete=ok)
  if d:
   cnt,r=d;u,v,l,a,b=r;P=Program([S],[Rule(0,Pattern(Q.h,Q.d,(a,b)),(u,v,l),1,1,k)]);X=ContextModel(P,Role(S,Q,u,v,l,a,b,{}),gap)
   w=X.pack();rec.update(valid_paths=cnt,role=list(r),parser_bytes=len(w))
   # Source-only lexical reversible code on exactly the graph spans
   # proposed by this source structure; charge schema and literal layout.
   source=[q[3]for q in E];c0=sum(len(field(q))for q in source);cs,parsed,total=score(S,source,True)
   rec.update(source_literal_bytes=c0,source_schema_code=cs,parsed_rows=parsed,total_rows=total)
   rank=(cnt,c0-cs,-len(w))
   if cnt and (best is None or rank>best[0]):best=(rank,X,key)
  support.append(rec)
  if not ok:complete=False;break
 if best is None:
  result=dict(status='unresolved/no complete promising source candidate',balanced=rows,groups=len(groups),offered=support,seconds=perf_counter()-t0,complete=complete)
 else:
  _,X,key=best;Path(out+'_context.bin').write_bytes(X.pack());s=perf_counter();Z,ok=fast_contexts(raw,X,X.gap,end)
  result=dict(status='candidate selected by source-visible path coverage and source reversible code, not global raw optimum',balanced=rows,groups=len(groups),offered=support,selected=dict(schema_hex=X.program.schemas[0].pack().hex(),role=[X.role.u,X.role.v,X.role.r,X.role.a,X.role.b],query_count=X.role.Q.m,gap_hex=X.gap.hex(),parser_bytes=len(X.pack()),source_candidates=best[0][0]),fixed_context_complete=ok,fixed_contexts=len(Z),unique_onsets=len({i for i,z in Z}),fixed_context_seconds=perf_counter()-s,seconds=perf_counter()-t0,complete_proposal_menu=complete,raw_sha=hashlib.sha256(raw).hexdigest(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  if ok:
   import base64
   q=lambda w:base64.b64encode(w).decode();Path(out+'_contexts.jsonl').write_text(''.join(json.dumps({'i':i,'edges':[[q(a),q(b),q(l)]for a,b,l in e],'a':q(a),'b':q(b)})+'\n'for i,(e,a,b)in Z))
 Path(out+'_result.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items()if k not in ('balanced','offered')})
if __name__=='__main__':main(*sys.argv[1:])
