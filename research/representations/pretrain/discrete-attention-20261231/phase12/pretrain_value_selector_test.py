"""Independent finite enumeration of wire choices/rates on small causal feature fixtures. Real implementation uses concavity/sparse trie, not this exhaustive control."""
import math,itertools,random
import pretrain_value_selector as s
from pretrain_value_run_law import logratio
def brute(ix,types,d=0,terminal=False):
 def gain(typ,age,j):
  total=0.
  for gap,y,c,lp,h,k in ix:
   hist=h if typ==1 else k
   total+=logratio(lp,hist[age] if age<len(hist) else b'',y,j/256,c)
  return total
 opts=[(0.,b'')]
 for typ in types:
  for age in range(max((len(r[3+typ]) for r in ix),default=0)):
   v,j=max((gain(typ,age,j),j) for j in range(1,256));opts.append((v,s.packleaf(typ,age,j)))
 if not terminal and any(len(r[0])>d for r in ix):
  subs={}
  for r in ix:
   k=0 if len(r[0])==d else 1+r[0][-1-d];subs.setdefault(k,[]).append(r)
  choices=[]
  for k,ss in sorted(subs.items()):
   g,w=brute(ss,types,d+1,k==0);choices.append((k,g,w))
  for keep in itertools.product([0,1],repeat=len(choices)):
   cs=[(k,g,w) for i,(k,g,w) in zip(keep,choices) if i and w]
   if cs:opts.append((sum(g for k,g,w in cs),b'\x03'+s.vi(len(cs))+b''.join(s.vi(k)+w for k,g,w in cs)))
 return min(opts,key=lambda x:s.wire_rank(*x))
def test():
 rng=random.Random(119);diff=0.;norm=0
 for t in range(12):
  rows=[];words=[b'34',b'1',b'33'];gaps=[b'',b' ',b'a ',b'b ',b':']
  for i in range(8+t):
   h=tuple(rng.choices(words,k=rng.randrange(4)));k=tuple(rng.choices(words,k=rng.randrange(3)))
   g=rng.choice(gaps);y=rng.choice(words);c=bool(rng.randrange(3));y=y if c else y[:1]
   rows.append((g,y,c,-rng.uniform(1,17),h,k))
  for types in [(1,),(1,2)]:
   wire,st=s.fit(rows,types);g,w=brute(rows,types);ref=max(0,g-8*s.LN2*(3+len(w))) if w else 0.
   diff=max(diff,abs(ref-st['net']));assert abs(ref-st['net'])<1e-9,(ref,st)
   a=s.parse(wire);replay=sum(logratio(lp,*((lambda w:(w[0],y,w[1],c))(s.choice(a,gap,h,k)))) for gap,y,c,lp,h,k in rows)
   assert abs(st['gain']-replay)<1e-9;norm+=1
 return {'fits_against_independent_full_grid_and_tree':norm,'worst_net_difference_nats':diff}
if __name__=='__main__':print(test())