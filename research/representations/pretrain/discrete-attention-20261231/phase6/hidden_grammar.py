"""Independent prospective evaluation: ambiguous document-mode inference with and without
real demonstration, no new fitting. All options/hidden labels used only for scoring.
"""
import base64,collections,copy,hashlib,json,math,sys,time
from raw_mixture_grammar_protocol import groups
from raw_mixture_grammar_deploy import load
from raw_mixture_grammar import Mixed
from record_fold import bgp
def lk(d,s):return math.fsum(d.observe(x) for x in s)
def clone(d):
 q=copy.copy(d);q.logw=d.logw.copy();q.experts=[]
 for e in d.experts:
  v=copy.copy(e);v.hist=list(e.hist);v.mem=dict(e.mem);v.row=bytearray(e.row);q.experts.append(v)
 return q
def greedy(d,cap,bmode,check):
 q=clone(d);out=b'';mx=0.
 for _ in range(cap):
  e=q.experts[0];key=tuple(e.hist)
  if key not in bmode:bmode[key]=max(range(256),key=lambda x:bgp(e.bg,e.hist,x))
  cand={bmode[key],*(e.target[e.offset] for e in q.experts if e.target is not None)}
  mxlaw=lambda x:math.fsum(math.exp(w)*e.prob(x) for w,e in zip(q.logw,q.experts))
  x=min(cand,key=lambda z:(-mxlaw(z),z))
  if check:
   vec=q.vec();mx=max(mx,abs(math.fsum(vec)-1));assert x==max(range(256),key=vec.__getitem__)
  out+=bytes((x,));q.observe(x)
  if x==10:break
 return out,mx
def score(d,choices,target,reply):
 ys=sorted(set(choices));logs={y:lk(clone(d),y) for y in ys};win=min(ys,key=lambda y:(-logs[y],y));lx=logs[target];hi=max(logs.values())
 norm=hi+math.log(math.fsum(math.exp(p-hi) for p in logs.values()))
 return dict(ok=int(reply==target),rank=int(win==target),p=math.exp(lx),bits=(norm-lx)/math.log(2),binary=len(ys)==2,ended=int(reply.endswith(b'\n')),logp=lx)
class Cell:
 def __init__(self):self.n=self.pairs=self.greedy=self.both=self.rank=self.rankboth=self.ended=self.binary=0;self.p=self.bits=0.
 def add(self,vs):
  self.n+=len(vs);self.pairs+=1;self.greedy+=sum(v['ok'] for v in vs);self.both+=all(v['ok'] for v in vs);self.rank+=sum(v['rank'] for v in vs);self.rankboth+=all(v['rank'] for v in vs);self.ended+=sum(v['ended'] for v in vs);self.p+=sum(v['p'] for v in vs);self.bits+=sum(v['bits'] for v in vs);self.binary+=sum(v['binary'] for v in vs)
 def emit(self):return dict(n=self.n,pairs=self.pairs,greedy=self.greedy,both=self.both,rank=self.rank,rankboth=self.rankboth,ended=self.ended,mean_p=self.p/self.n,n_distinct_binary=self.binary,conditional_bits_among_genuinely_distinct=self.bits/self.binary if self.binary else None)
def run(template,qs,cap):
 d0=template;T=collections.defaultdict(Cell);ll=0.;bytes0=0;mx=0.;bmode={}
 for i,(a,b) in enumerate(qs):
  p=a.prefixes[0];assert p==b.prefixes[0] and a.choices==b.choices
  c1,c2=a.choices;f1=c1[0]!=c1[1];f2=c2[0]!=c2[1]
  qs2=a.prefixes[1][len(p)+len(c1[a.mode]):];assert b.prefixes[1]==p+c1[b.mode]+qs2 and a.prefixes[1]==p+c1[a.mode]+qs2
  d=clone(d0);l0=lk(d,p);rep,err=greedy(d,cap,bmode,i==0);mx=max(mx,err)
  q1=[];q2=[];qf=[];fr=clone(d);lk(fr,rep+qs2);own,err=greedy(fr,cap,bmode,i==0);mx=max(mx,err)
  for item in (a,b):
   y1=c1[item.mode];y2=c2[item.mode];s1=score(d,c1,y1,rep);h=clone(d);l1=lk(h,y1+qs2);rep2,err=greedy(h,cap,bmode,i==0);mx=max(mx,err)
   s2=score(h,c2,y2,rep2);sf=score(fr,c2,y2,own)
   assert item.raw==p+y1+qs2+y2;ll+=l0+l1+s2['logp'];bytes0+=len(item.raw);q1.append(s1);q2.append(s2);qf.append(sf)
  T['Q1_all'].add(q1);T['Q2_external_all'].add(q2);T['Q2_own_all'].add(qf)
  if f1:T['Q1_conflict'].add(q1)
  elif f2:T['Q2_external_first_uninformative_second_conflict'].add(q2)
  if f1 and f2:T['Q2_external_both_conflict'].add(q2);T['Q2_own_both_conflict'].add(qf)
 return dict(raw_bytes=bytes0,full_raw_bpb=-ll/bytes0/math.log(2),max_norm_error_in_prefix_checks=mx,metrics={k:v.emit() for k,v in T.items()})
def main(w):
 st=time.perf_counter();cp=base64.b64decode(w['checkpoint']);one=base64.b64decode(w['single_cp']);assert hashlib.sha256(cp).hexdigest()==w['sha']
 tr=groups('train',3,65400);assert sum(len(e.raw) for g in tr for e in g)==w['data_bytes'];cap=max(len(l) for g in tr for e in g for l in e.raw.splitlines(True))
 M=load(cp);sep=tuple(set(e.spec[0] for e in M.experts if e.spec));assert len(sep)==1
 kernels={'posterior':M,'reset_each_record':load(cp,reset_outer=sep[0]),'global_single':load(one),'background':Mixed(M.experts[0].bg,[(4,b'')])}
 out={};tim={}
 for n in [3,5]:
  gs=groups('development',n,65400);h=hashlib.sha256()
  for g in gs:
   for e in g:h.update(len(e.raw).to_bytes(8,'big')+e.raw)
  result={}
  for k,u in kernels.items():
   s=time.perf_counter();result[k]=run(u,gs,cap);tim[str(n)+'.'+k]=time.perf_counter()-s
  out[str(n)]=dict(digest=h.hexdigest(),pairs=len(gs),scores=result)
 print(json.dumps(dict(nbytes=[len(cp),len(one)],sha=[hashlib.sha256(b).hexdigest() for b in (cp,one)],train_bytes=w['data_bytes'],cap=cap,wall_total_s=time.perf_counter()-st,wall_s=tim,results=out,official_test=False),indent=2))
if __name__=='__main__':main(json.load(open(sys.argv[1])))
