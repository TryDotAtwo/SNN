"""Evaluator-only prior expression identity exclusion. No model scores,
prior answer labels returned, or oracle queried. Candidate generator
uses only the frozen source ambiguity and learned raw grammar.
"""
from pathlib import Path
from itertools import combinations
from nested_listops_generate import rng,tree,tokens,reducer
from learned_joint_shared import SharedJoint
from nested_expr_parser import Parser
import json,hashlib
sha=lambda z:hashlib.sha256(z).hexdigest();seen=set(json.load(open('nested_raw_fit_expression_hashes.json')));oldN=len(seen)
for domain in ('test','test-phase66-opaque-v1'):
 r=rng(domain);n=0
 while n<1000:
  x,_,_,_=tree(r,1,True);h=sha(x)
  if h in seen:continue
  seen.add(h);n+=1
r=rng('stress-phase67-shared-v1');n=0;cap=json.load(open('nested_raw_fit_meta.json'))['max_arity']
while n<1000:
 k=r.randrange(len(tokens()));a=r.randint(cap+1,2*cap);C=[tree(r,2,False)for i in range(a)];x=b'('+tokens()[k]+b' '+b' '.join(t[0]for t in C)+b')';h=sha(x)
 if h in seen:continue
 seen.add(h);n+=1
P=json.load(open('learned_quantile_active_frozen.json'));M=SharedJoint.read(Path('learned_joint_phase67.bin').read_bytes());G=Parser.read(M.parser);u,v=P['pair'];a=M.atoms_bank[M.ranks.index(u)];b=M.atoms_bank[M.ranks.index(v)];op=M.ops[M.modes.index(4)];tried=0;m=1
while True:
 candidates=[]
 for I in combinations(range(2*m),m):
  I=set(I);X=[a if k in I else b for k in range(2*m)];q=len(X)+1;j=G.grammar.operator if G.grammar.operator>=0 else q+G.grammar.operator;X.insert(j,op);x=G.grammar.opener+G.grammar.sep.join(X)+G.grammar.closer;tried+=1
  if sha(x)not in seen:candidates.append(x)
 if candidates:
  x=min(candidates,key=lambda z:(len(z),z));break
 m+=1
prompt=x+G.suffix;Path('learned_quantile_active_private.prompt').write_bytes(prompt);P.update(arity=2*m,query_bytes=len(prompt),exclude_prior_ids=len(seen),candidates_checked=tried,source_expression_ids=oldN,selected_expression_sha=sha(x),oracle_not_called=True,dedup_policy='all exact operand permutations at increasing equal multiplicities, first novel minimum raw bytes');P['source_sha']['learned_quantile_active_private.prompt']=sha(prompt);P['source_sha']['learned_quantile_active_preflight.py']=sha(Path('learned_quantile_active_preflight.py').read_bytes());Path('learned_quantile_active_frozen.json').write_text(json.dumps(P,indent=2));print({k:P[k]for k in ['arity','query_bytes','exclude_prior_ids','candidates_checked','selected_expression_sha','oracle_not_called']})
