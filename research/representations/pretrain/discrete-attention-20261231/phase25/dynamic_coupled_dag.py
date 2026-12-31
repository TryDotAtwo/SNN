"""Exact tied discrete counterfactuals in a coupled causal DAG.
Known fixed topological node identities, pure local evaluators, mediated reads.
No finite product-state enumeration. Accepted edits update dynamic read traces.
"""
from dataclasses import dataclass
from collections import defaultdict
import heapq,time,json
from random import Random
@dataclass
class Counts:
 calls:int=0
 reads:int=0
 queue_edges:int=0
 queue_pushes:int=0
 changed_values:int=0
 changed_dependencies:int=0
@dataclass
class Trial:
 version:int
 edits:dict
 changes:dict
 delta:object
 work:Counts
class DAG:
 def __init__(self,p,funcs):self.p=dict(p);self.funcs=tuple(funcs)
 def eval_node(self,i,get,work):
  deps=set()
  def rd(k):
   if k[0]=='v' and not 0<=k[1]<i:raise ValueError('not a causal read')
   if k[0] not in ('v','p'):raise ValueError('untracked read')
   deps.add(k);work.reads+=1;return get(k)
  y,c=self.funcs[i](rd);work.calls+=1;return y,c,deps
 def eager(self,p=None):
  p=self.p if p is None else p;R=[];w=Counts();loss=0
  for i in range(len(self.funcs)):
   y,c,d=self.eval_node(i,lambda k:p[k[1]]if k[0]=='p'else R[k[1]][0],w);R.append((y,c,d));loss+=c
  return R,loss,w
class Trace:
 def __init__(self,D):
  self.D=D;self.p=D.p.copy();self.R,self.loss,self.prep=D.eager(self.p);self.rev=defaultdict(set);self.version=0
  for i,(y,c,deps)in enumerate(self.R):
   for d in deps:self.rev[d].add(i)
 def trial(self,J):
  J={k:v for k,v in J.items()if v!=self.p[k]};w=Counts();updates={};sched=set();H=[];delta=0
  def notify(d):
   for i in self.rev.get(d,()):
    w.queue_edges+=1
    if i not in sched:sched.add(i);heapq.heappush(H,i);w.queue_pushes+=1
  for k in J:notify(('p',k))
  def get(k):
   if k[0]=='p':return J.get(k[1],self.p[k[1]])
   i=k[1];return updates.get(i,self.R[i])[0]
  while H:
   i=heapq.heappop(H);y,c,deps=self.D.eval_node(i,get,w);old,oldc,oldd=self.R[i];updates[i]=(y,c,deps);delta+=c-oldc
   if deps!=oldd:w.changed_dependencies+=1
   if y!=old:w.changed_values+=1;notify(('v',i))
  return Trial(self.version,J,updates,delta,w)
 def commit(self,T):
  if T.version!=self.version:raise ValueError('stale trial')
  for k,v in T.edits.items():self.p[k]=v
  for i,(y,c,deps)in T.changes.items():
   old=self.R[i][2]
   for d in old-deps:self.rev[d].remove(i)
   for d in deps-old:self.rev[d].add(i)
   self.R[i]=(y,c,deps)
  self.loss+=T.delta;self.version+=1
 def graph_records(self):return len(self.R)+sum(len(x)for x in self.rev.values())

def coupled(T,H,K,seed):
 R=Random(seed);p={k:R.randrange(16)for k in range(K)};fs=[];inputs=[R.randrange(K)for _ in range(T)];init=[R.randrange(2)for _ in range(H)];targets=[R.randrange(2)for _ in range(T)]
 for t in range(T):
  for h in range(H):
   def cell(rd,t=t,h=h):
    a=rd(('v',(t-1)*(H+1)+h))if t else init[h]
    # Dynamic activation address influenced by learned rule and state.
    q=rd(('p',(inputs[t]+h+a)%K));j=(h+(q>>2)+a)%H
    b=rd(('v',(t-1)*(H+1)+j))if t else init[j]
    # State-dependent secondary parameter, arbitrary 2-input bool function.
    f=rd(('p',(inputs[t]+h+b+(q&3))%K));z=(f>>(2*a+b))&1
    return z,0
   fs.append(cell)
  def head(rd,t=t):
   k=rd(('p',inputs[t]))%H;a=rd(('v',t*(H+1)+k));b=rd(('v',t*(H+1)+(k+1+a)%H));return a^b,int((a^b)!=targets[t])
  fs.append(head)
 return DAG(p,fs)

def test():
 R=Random(392);rows=[];n=0;commits=0;changed_reads=0;start=time.perf_counter()
 for T,H,K in [(2,1,1),(10,5,9),(32,8,21),(50,20,53),(80,64,91)]:
  D=coupled(T,H,K,R.randrange(1<<32));A=Trace(D);nlocal=direct=edges=reads=0;base=A.prep.calls;baseline=A.graph_records()
  for epoch in range(4):
   editsets=[{k:a}for k in D.p for a in range(16) if a!=A.p[k]]
   # Compare all local alternatives for small controls; for larger cases a
   # deterministic sample from same algebra limits reference test cost only.
   if H>=20:editsets=R.sample(editsets,2*K)
   editsets += [{k:R.randrange(16)for k in R.sample(list(D.p),min(4,K))}for _ in range(K)]
   candidates=[]
   for J in editsets:
    trial=A.trial(J);w=A.p|J;r,l,z=D.eager(w);assert trial.delta==l-A.loss
    for i,a in enumerate(r):assert trial.changes.get(i,A.R[i])==a
    nlocal+=trial.work.calls;direct+=z.calls;edges+=trial.work.queue_edges;reads+=trial.work.reads;changed_reads+=trial.work.changed_dependencies;n+=1;candidates.append(trial)
   best=min(candidates,key=lambda x:x.delta)
   if best.delta>=0:break
   A.commit(best);commits+=1;r,l,z=D.eager(A.p);assert l==A.loss and r==A.R
   rev=defaultdict(set)
   for i,(_,_,d)in enumerate(r):
    for k in d:rev[k].add(i)
   assert dict(rev)=={k:v for k,v in A.rev.items()if v}
  rows.append(dict(T=T,H=H,K=K,nodes=len(D.funcs),joint_state_space=f'2^{H}',initial_trace_records=baseline,prep=base,counterfactual_calls=nlocal,direct_calls=direct,actual_read_calls=reads,reverse_edge_visits=edges,final_loss=A.loss))
 # Explicit committed dependency switch with unchanged output: later edits
 # must follow the newly read key, not incumbent. Cost changed separately.
 def f(rd):return rd(('p',1+rd(('p',0)))),0
 D=DAG({0:0,1:5,2:5},[f]);A=Trace(D);a=A.trial({0:1});assert not a.delta and a.work.changed_values==0 and a.work.changed_dependencies==1;A.commit(a);b=A.trial({2:7});assert b.changes[0][0]==7;assert A.trial({1:8}).changes=={}
 out=dict(exact_trials=n,strict_commits=commits,changed_dependency_records=changed_reads,seconds=time.perf_counter()-start,rows=rows,scope='manufactured coupled recurrent boolean cells, fixed node universe, dynamic read edges; work counts not GPU timing')
 open('dynamic_coupled_dag_check.json','w').write(json.dumps(out,indent=2));print(out)
if __name__=='__main__':test()
