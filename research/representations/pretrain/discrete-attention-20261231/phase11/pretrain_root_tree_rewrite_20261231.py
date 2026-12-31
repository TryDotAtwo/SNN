"""TRAIN-only generic tree-to-tree rewrite proposal from learned raw pair grammar.
Raw LF record framing and a generic ASCII byte-class lexical prior are explicit.
No AST, prompt delimiter, answer labels, or output computation.
"""
import collections,base64,json,sys,time,math,pickle,zlib,re
from joint_antiunification import term,var,infer,vars,match,inst
from pretrain_raw_tree_prefix import parse
from raw_rewrite import bgtrain,logs,uv,field
PAIRS=((40,41),(91,93),(123,125)) # learned frozen RTS1; read this as serialized input
PAT=re.compile(rb'[A-Za-z0-9_]+|[ \t\r]+|[^A-Za-z0-9_ \t\r]')
def leaf(b):return term(b)
def tree(b,mode):
 def conv(n):
  if n.kind=='raw':
   x=b[n.start:n.end]
   if mode==0:return term('raw',leaf(x))
   return term('raw',*(leaf(y) for y in PAT.findall(x)))
  return term(('pair',n.opener,n.closer,n.kind),*(conv(z) for z in n.children))
 return term('line',*(conv(n) for n in parse(b,PAIRS)))
def shape(t):
 if isinstance(t[1],bytes):return 'B'
 return (t[1],tuple(shape(x) for x in t[2]))
def typed_match(p,x,S):
 if p[0]=='V':return x[0]=='T' and isinstance(x[1],bytes) and not x[2] and S.setdefault(p[1],x)==x
 if x[0]!='T' or p[1]!=x[1] or len(p[2])!=len(x[2]):return False
 return all(typed_match(a,b,S) for a,b in zip(p[2],x[2]))
def restore(t):
 s=t[1]
 if isinstance(s,bytes):return s
 c=b''.join(restore(x) for x in t[2])
 if isinstance(s,tuple):
  _,op,cl,k=s
  return (bytes([op]) if op>=0 else b'')+c+(bytes([cl]) if cl>=0 else b'')
 return c
def wire(t):
 if t[0]=='V':return b'v'+uv(t[1])
 s=t[1]
 if isinstance(s,bytes):return b'b'+field(s)
 if s=='line': tag=b'l'
 elif s=='raw':tag=b'r'
 else:
  _,op,cl,k=s;tag=b'p'+uv(op+1)+uv(cl+1)+bytes([('closed','mismatch','pending','unmatched').index(k)])
 return tag+uv(len(t[2]))+b''.join(wire(x) for x in t[2])
def run(fn,mode):
 t0=time.perf_counter();D=[base64.b64decode(x) for x in json.load(open(fn))['docs_base64']]
 # split by raw document index BEFORE any candidate fit; same source path but internal isolated validation
 n=len(D); fit=D[:n*4//5];dev=D[n*4//5:]
 B=bgtrain(fit);print('built base',len(fit),len(dev),flush=True)
 def extract(ds):
  groups=collections.defaultdict(list); rows=[]
  for di,d in enumerate(ds):
   ps=d.split(b'\n');L=logs(B,d);j=0;old=None
   for i,x in enumerate(ps):
    if i==len(ps)-1 and not x:break
    done=i<len(ps)-1;y=x+b'\n' if done else x
    lp=math.fsum(L[j:j+len(y)]);j+=len(y)
    if old is not None:
     rows.append((old,x,done,lp))
    if done:old=x
  return rows
 R=extract(fit);V=extract(dev)
 T={b:tree(b,mode) for b in set(x for row in R for x in row[:2])}
 assert all(restore(t)==b for b,t in T.items())
 S={b:shape(t) for b,t in T.items()}
 G=collections.defaultdict(set);IX=collections.defaultdict(list)
 for i,(x,y,done,lp) in enumerate(R):
  IX[S[x]].append(i)
  if done:G[(S[x],S[y])].add((x,y))
 print('pairs/groups/distinct lines',len(R),len(G),len(T),flush=True)
 # Whole input/output structural shape grouping is train-only candidate generation;
 # deterministic impossible groups rejected via general joint anti-unification criterion.
 rules=[];bad=0;single=0
 for (sx,sy),g in G.items():
  if len(g)<2:single+=1;continue
  p,q,ok=infer([(T[x],T[y]) for x,y in sorted(g)])
  if not ok:bad+=1;continue
  if not vars(p) or not vars(q):continue # literals in exact comparator, focus generalization
  rs=(p,q)
  hit=[]
  for i in IX[sx]:
   x,y,done,lp=R[i];sub={}
   if typed_match(p,T[x],sub):
    yp=restore(inst(q,sub))
    hit.append((i,(y==yp) if done else (yp+b'\n').startswith(y)))
  if hit:rules.append((rs,hit,len(wire(p))+len(wire(q))+2))
 print('open candidates',len(rules),'inconsistent',bad,'unique',single,'time',time.perf_counter()-t0,flush=True)
 # One winner per record source, first-match selection. Each proposed gate proper mixture with normalized base.
 # All hit includes mismatches. At complete correct target, mass adds to base; partial end considered no exact LF.
 def gain(lp,correct,g):
  if not correct:return math.log1p(-g)
  return math.log(g+(1-g)*math.exp(lp))-lp
 for kind in ('open','literal','joint'):
  cand=list(rules) if kind!='literal' else []
  if kind!='open':
   H=collections.defaultdict(list)
   for i,(x,y,d,lp) in enumerate(R):H[x].append(i)
   for x,I in H.items():
    for y,count in collections.Counter(R[i][1] for i in I if R[i][2]).items():
     if count<2:continue
     p=T[x];q=T[y];cand.append(((p,q),[(i,(R[i][1]==y) if R[i][2] else (y+b'\n').startswith(R[i][1])) for i in I],len(field(x))+len(field(y))+2))
  un=set(range(len(R)));selected=[];gates=(.25,.5,.75) # fixed three representable byte gates, model chooses on fitness
  # deterministic first-match greedy; compute per candidate after overlaps.
  GAIN=[[[gain(row[3],ok,g) for g in gates] for ok in (False,True)] for row in R]
  def score(r):
   pq,hit,c=r;h=[(i,ok) for i,ok in hit if i in un]
   if not h:return (-math.inf,0,0,[])
   opts=[]
   for gi,g in enumerate(gates):
    raw=math.fsum(GAIN[i][int(ok)][gi] for i,ok in h);opts.append((raw-8*c*math.log(2),g,raw,h))
   return max(opts,key=lambda x:x[0])
  # greedy approximate candidate ordering, exact score on still-uncovered rows; no optimality claim
  scores=[score(r)[0] for r in cand];order=sorted(range(len(cand)),key=lambda i:scores[i],reverse=True)
  total=0;sz=0
  for i in order:
   net,g,raw,h=score(cand[i])
   if net<=0:continue
   un.difference_update(j for j,_ in h);selected.append((cand[i][0],g));total+=raw;sz+=cand[i][2]
  module=b'TRW1'+bytes([mode])+uv(len(selected))
  need_parser=any(vars(pq[0]) for pq,g in selected);module+=bytes([need_parser])+(bytes.fromhex('5254533100ff0328295b5d7b7d') if need_parser else b'')
  for (p,q),g in selected:
   module+=bytes([bool(vars(p)),int(g*4)])+(wire(p)+wire(q) if vars(p) else field(restore(p))+field(restore(q)))
  assert len(module)==sz+5+len(uv(len(selected)))+1+13*need_parser
  import hashlib
  VD={b:tree(b,mode) for b in set(x for row in V for x in row[:2])}
  # pattern shape includes vars: instead index by original constructor shape with wildcard leaf representation.
  # Actual matching full list, grouping via root child arity.
  Q=collections.defaultdict(list); Lit={}
  for rank,(pq,g) in enumerate(selected):
   if vars(pq[0]):Q[(pq[0][1],len(pq[0][2]))].append((rank,pq,g))
   else:Lit.setdefault(restore(pq[0]),(rank,pq,g))
  vgain=0;vc=0;vh=0;openhits=0
  for x,y,done,lp in V:
   tx=VD[x]
   cands=Q[(tx[1],len(tx[2]))]; lit=Lit.get(x)
   for _,(p,q),g in sorted(cands+([lit] if lit else [])):
    sub={}
    if typed_match(p,tx,sub):
     yp=restore(inst(q,sub));ok=(yp==y) if done else (yp+b'\n').startswith(y);vgain+=gain(lp,ok,g);vh+=1;vc+=ok;openhits+=bool(vars(p));break
  print(kind,'candidates',len(cand),'selected',len(selected),'rulebytes',sz,'train_gain',total,'dev gain',vgain,'dev hits/correct/open',vh,vc,openhits,flush=True)
  # Persist only aggregates by default; learned source atoms not for publication.
  ans={'mode':mode,'arm':kind,'fit_docs':len(fit),'dev_docs':len(dev),'fit_bytes':sum(map(len,fit)),'dev_bytes':sum(map(len,dev)),'fit_pairs':len(R),'dev_pairs':len(V),'candidates':len(cand),'open_candidates':len(rules),'selected':len(selected),'rulebytes':sz,'modulebytes':len(module),'module_sha256':hashlib.sha256(module).hexdigest(),'train_gain':total,'dev_gain':vgain,'dev_hits':vh,'dev_correct':vc,'dev_open_hits':openhits,'seconds':time.perf_counter()-t0}
  open('tree_rewrite_'+str(mode)+'_'+kind+'.json','w').write(json.dumps(ans,indent=2))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))