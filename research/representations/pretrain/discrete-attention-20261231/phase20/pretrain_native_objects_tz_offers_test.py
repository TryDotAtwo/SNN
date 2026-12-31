from tz_offers import Sources
from tz_deploy import Model
class Dummy:
 def step(self,c):return (.00390625,None,None,None,None)
def check(docs,w):
 A=Sources(w);ref=Model(w);stats=[]
 for d in docs:
  A.reset();ref.reset();ref.base=Dummy();scan=0
  for c in d:
   assert A.offers()==ref.acting();p=A.scalar(1/256,c);qq=ref.step(c)[0];assert p==qq;A.observe(c);scan+=1
  stats.append(dict(bytes=scan,captured=A.captured_bytes,completed_runs=A.completed,captured_runs=A.captures,peak_open_captured_bytes=A.max_cap,lex_slots=len(A.lex),object_pairs=len(A.obj),front_trie_nodes=len(A.trie)))
 A.reset();x=next(j for j in range(256) if (int(j in A.S),None) not in A.ls and (int(j in A.S),None) not in A.ns and (int(j in A.S),None)!=A.a);n=max([len(m) for m in A.term.values()]or[0])+1
 for _ in range(n):A.observe(x)
 assert A.cap is None and A.n==n and A.t==-1
 return dict(documents=stats,conditional_unbounded_filler_test_min_length=n,correct=True)
