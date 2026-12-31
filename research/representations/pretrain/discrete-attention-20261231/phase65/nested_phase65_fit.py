from pathlib import Path
from collections import Counter,defaultdict
from time import perf_counter
import json,hashlib
from nested_expr_parser import Grammar,Parser,Tree,events
from nested_semantic_heads import leaves,fit
from nested_reduction_program import Domain
raw=Path('nested_raw_fit.raw').read_bytes();base=Path('nested_raw_ppm_base.bin').read_bytes();g=json.loads(Path('nested_phase65_grammar.json').read_text())
def convert(t):return t if isinstance(t,bytes) else (t.op,tuple(map(convert,t.children)))
# Recurrent prefix proposals at causal completed top-level nodes, a
# distinct structural interface from all-inner nodes (no answer labels).
# Extend only observed branching/repeated prefix paths; a singleton is
# not offered under this declared proposal family, not a global prune.
# Among proposals choose largest bank support, then shortest parser fee.
G=None
for row in g['offers']:
 H=Grammar.read(bytes.fromhex(row['grammar']));R=events(raw,Parser(H,b'',1));Z=[(i,convert(z))for i,z in R];A=tuple(sorted({a for i,z in Z for a in leaves(z)}))
 try:Domain(A)
 except (ValueError,IndexError):continue
 if Z:G=H;break
assert G is not None
start=perf_counter();C=[];stack=[(b'',Z)];work=0;deadline=start+83.846
while stack and perf_counter()<deadline:
 s,L=stack.pop();M=[(i+len(s),t)for i,t in L];n=sum(any(raw.startswith(a,i)for a in A)for i,t in M);P=Parser(G,s,1);C.append((n,-len(P.pack()),len(L),s));work+=len(L)
 D=defaultdict(list)
 for i,t in L:
  p=i+len(s)
  if p<len(raw):D[raw[p:p+1]].append((i,t))
 stack.extend((s+c,V)for c,V in sorted(D.items(),reverse=True)if len(V)>1)
C.sort(reverse=True);n,fee,k,s=C[0];P=Parser(G,s,1);Z=tuple((i,convert(z))for i,z in events(raw,P));assert len(Z)==k
J=dict(grammar=G.pack().hex(),parser=P.pack().hex(),source_price=row['price'],context_count=len(Z),atom_count=len(A),supported=n,source_count=len(R),suffix_proposals=len(C),prefix_work=work,complete_recurrent_menu=not stack,seconds=perf_counter()-start,top=[dict(matches=a,parser_bytes=-b,support=c,suffix=d.hex())for a,b,c,d in C[:12]])
Path('nested_phase65_parser.json').write_text(json.dumps(J,indent=2));print(J,flush=True)
# same causal parser, learned primitive/fold/prior/flat arms; full raw comparator later.
res=fit(raw,Z,P.pack(),base,G.opener,'nested_phase65',83.846);print(json.dumps(res,indent=2),flush=True)
