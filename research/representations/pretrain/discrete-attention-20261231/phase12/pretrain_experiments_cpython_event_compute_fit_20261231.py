"""Exact whole-record primitive mixture fitting on raw FIT docs. No AST, prompt labels or eval."""
import math, collections, hashlib, itertools, json, struct, time, resource, base64, sys
from dataclasses import dataclass
from event_support import *
def ve(x):
 assert x>=0;a=bytearray()
 while x>=128:a.append((x&127)|128);x>>=7
 a.append(x);return bytes(a)
def bs(b):return ve(len(b))+b
def keybytes(k):return ve(len(k)-1)+b''.join(bs(p) for p in k)
def selbytes(s):return ve(s[0]*2+s[1])
@dataclass(frozen=True)
class Rule:
 typ:int
 w:int=0
 op:str=''
 sels:tuple=()
 p:bytes=b''
 s:bytes=b''
 y0:bytes=b''
 y1:bytes=b''
 table:tuple=()
 arg:int=0
 literal:bytes=b''
def wire(r):
 out=bytes([r.typ])
 if r.typ==4: # independent tuple lookup gates
  out+=struct.pack('<I',len(r.table))
  for raw,w,y in r.table:out+=b''.join(bs(x) for x in raw)+bytes([w])+bs(y)
  return out
 out+=bytes([r.w])
 if r.typ==0:return out+bs(r.y0)
 if r.typ==1:return out+bytes([OPS.index(r.op)])+b''.join(selbytes(s) for s in r.sels)+bs(r.p)+bs(r.s)
 if r.typ==2:return out+selbytes(r.sels[0])+bs(r.p)+bs(r.s)
 if r.typ==3:return out+bytes([OPS.index(r.op)])+b''.join(selbytes(s) for s in r.sels)+bs(r.y0)+bs(r.y1)
 if r.typ==5:return out+ve(r.arg)+bs(r.literal)+bs(r.y0)+bs(r.y1)
 raise ValueError("type")
def commonprefix(a,b):
 i=0;n=min(len(a),len(b))
 while i<n and a[i]==b[i]:i+=1
 return i
def front(prev,cur):
 n=commonprefix(prev,cur);return ve(n)+bs(cur[n:])
def bankwire(bank,cap,mode='front'):
 if not bank:return b''
 out=bytearray((b'ECP1' if mode=='front' else b'EFL1')+struct.pack('<II',cap,len(bank)));prev=b''
 for k in sorted(bank,key=keybytes):
  kb=keybytes(k);out+=(front(prev,kb) if mode=='front' else kb)+wire(bank[k]);prev=kb
 return bytes(out)
def choose_front(entries,cache):
 # Exact dynamic path over sorted distinct keys. One best independently scored body per key.
 # Keep also negative body nodes; no unproved pruning by key cost.
 es=sorted(entries,key=lambda z:keybytes(z[0]));kb=[keybytes(x[0]) for x in es];dp=[];parent=[]
 def cost(a,b):
  k=(a,b)
  if k not in cache:cache[k]=8*len(front(a,b))
  return cache[k]
 for i,(k,r,net,g,h) in enumerate(es):
  z=net-cost(b'',kb[i]);pred=-1
  for j in range(i):
   q=dp[j]+net-cost(kb[j],kb[i])
   if q>z:z=q;pred=j
  dp.append(z);parent.append(pred)
 if not dp or max(dp)<=96:return [],0.
 j=max(range(len(dp)),key=lambda z:dp[z]);obj=dp[j]-96;selected=[]
 while j>=0:selected.append(es[j]);j=parent[j]
 return list(reversed(selected)),obj
class Reader:
 def __init__(self,b):self.b=b;self.p=0
 def read(self,n):
  if self.p+n>len(self.b):raise ValueError("truncated")
  a=self.b[self.p:self.p+n];self.p+=n;return a
 def u(self):return self.read(1)[0]
 def var(self):
  v=s=0
  while True:
   x=self.u();v|=(x&127)<<s
   if x<128:return v
   s+=7
   if s>63:raise ValueError("varint")
 def blob(self):return self.read(self.var())
 def done(self):
  if self.p!=len(self.b):raise ValueError("extra bytes")
def unpack_bank(raw,defaultcap):
 if not raw:return {},defaultcap
 p=Reader(raw)
 magic=p.read(4)
 if magic not in (b'ECP1',b'EFL1'):raise ValueError('magic')
 cap,n=struct.unpack('<II',p.read(8));out={};prev=b''
 for _ in range(n):
  if magic==b'ECP1':
   pref=p.var()
   if pref>len(prev):raise ValueError('prefix')
   kb=prev[:pref]+p.blob();z=Reader(kb);m=z.var();k=tuple(z.blob() for j in range(m+1));z.done()
  else:
   m=p.var();k=tuple(p.blob() for j in range(m+1));kb=keybytes(k)
  if kb<=prev:raise ValueError('noncanonical key order')
  prev=kb;typ=p.u()
  if k in out:raise ValueError("duplicate")
  if typ==4:
   count,=struct.unpack('<I',p.read(4));table=[]
   for _ in range(count):table.append((tuple(p.blob() for j in range(m)),p.u(),p.blob()))
   r=Rule(4,table=tuple(table))
  else:
   w=p.u()
   if not w:raise ValueError("gate")
   if typ==0:r=Rule(0,w,y0=p.blob())
   elif typ in (1,3):
    op=OPS[p.u()];narg=1 if op in dict(UN) else 2
    ss=tuple(divmod(p.var(),2) for j in range(narg))
    if typ==1:r=Rule(1,w,op,ss,p.blob(),p.blob())
    else:r=Rule(3,w,op,ss,y0=p.blob(),y1=p.blob())
   elif typ==2:r=Rule(2,w,sels=(divmod(p.var(),2),),p=p.blob(),s=p.blob())
   elif typ==5:r=Rule(5,w,y0=b'',y1=b'',arg=p.var(),literal=p.blob());r=Rule(5,w,y0=p.blob(),y1=p.blob(),arg=r.arg,literal=r.literal)
   else:raise ValueError("type")
  if any(j>=m for j,s in r.sels) or typ==5 and r.arg>=m:raise ValueError("operand")
  out[k]=r
 p.done();return out,cap
def trigger(r,k,raw,cap,lookup_cache=None):
 try:
  if len(raw)!=len(k)-1:return None,0
  if r.typ==0:a=r.y0
  elif r.typ==4:
   if lookup_cache is None:lookup_cache={x:(w,y) for x,w,y in r.table}
   h=lookup_cache.get(raw)
   return (h[1],h[0]) if h and len(h[1])<=cap and valid_event(h[1]) else (None,0)
  elif r.typ==2:
   j,s=r.sels[0];v=(b'-'+raw[j] if s and k[j].endswith(b'-') else raw[j]);a=r.p+v+r.s
  elif r.typ in (1,3):
   # Avoid arbitrary-size input decode beyond actual raw record resource.
   if any(len(raw[j])>cap for j,_ in r.sels):return None,0
   v=operation(r.op,argvalues(k,raw,r.sels),cap)
   if v is None:return None,0
   a=r.p+v+r.s if r.typ==1 else r.y1 if v else r.y0
  elif r.typ==5:a=r.y1 if raw[r.arg]==r.literal else r.y0
  else:raise ValueError("type")
  if len(a)>cap or not valid_event(a):return None,0
  return a,r.w
 except (ValueError,OverflowError):return None,0
class WB:
 def __init__(self,order=4):self.order=order;self.tables=[{} for _ in range(order+1)]
 @classmethod
 def fit(cls,docs,o=4):
  z=cls(o)
  for d in docs:
   for i,x in enumerate(d):
    for k in range(min(o,i)+1):
     h=d[i-k:i];row=z.tables[k].get(h)
     if row is None:z.tables[k][h]={x:1}
     else:row[x]=row.get(x,0)+1
  z.freeze();return z
 def freeze(self):
  # Each table row actual counts; totals and distinct support are derived runtime metadata.
  self.rows=[{h:(sum(r.values()),len(r),r) for h,r in t.items()} for t in self.tables]
 def probability(self,h,x):
  n,t,r=self.rows[0][b''];p=(r.get(x,0)+.5)/(n+128)
  for k in range(1,min(self.order,len(h))+1):
   z=self.rows[k].get(h[-k:])
   if z is not None:
    n,t,r=z;p=(r.get(x,0)+t*p)/(n+t)
  return p
 def distribution(self,h):
  n,t,r=self.rows[0][b''];v=[(r.get(x,0)+.5)/(n+128) for x in range(256)]
  for k in range(1,min(self.order,len(h))+1):
   z=self.rows[k].get(h[-k:])
   if z is not None:
    n,t,r=z;v=[(r.get(x,0)+t*v[x])/(n+t) for x in range(256)]
  return v
 def line_losses(self,docs):
  ret=[];total=0.
  for d in docs:
   i=0;out=[]
   for _x,r,_c,_a,_b in event_parts(d):
    n=0.
    for x in r:
     p=self.probability(d[max(0,i-self.order):i],x);n-=math.log2(p);i+=1
    out.append(n);total+=n
   assert i==len(d);ret.append(out)
  return total,ret
 def wire(self):
  out=bytearray(b'WBV1'+bytes([self.order]))
  for k,t in enumerate(self.tables):
   out+=ve(len(t))
   for h,r in sorted(t.items()):
    assert len(h)==k;out+=h+ve(len(r))
    for x,n in sorted(r.items()):out.append(x);out+=ve(n)
  return bytes(out)
 @classmethod
 def unpack(cls,b):
  p=Reader(b)
  if p.read(4)!=b'WBV1':raise ValueError('wb')
  z=cls(p.u())
  for k in range(z.order+1):
   for _ in range(p.var()):
    h=p.read(k);t={}
    for _ in range(p.var()):x,n=p.u(),p.var();t[x]=n
    z.tables[k][h]=t
  p.done();z.freeze();return z
def la(a,b):
 m=max(a,b);return m+math.log2(1+2**(min(a,b)-m))
LW=[None]+[math.log2(w/256) for w in range(1,256)]
LM=[math.log2(1-w/256) for w in range(256)]
def gain(w,n,hitloss):
 if not w:return 0.
 return (n-len(hitloss))*LM[w]+sum(la(LM[w],LW[w]+x) for x in hitloss)
def best_gate(n,hitloss):
 if not hitloss:return 0,0.
 # Difference of concave log likelihood is nonincreasing on the dyadic grid.
 lo,hi=0,255
 while lo<hi:
  m=(lo+hi)//2
  if gain(m,n,hitloss)<gain(m+1,n,hitloss):lo=m+1
  else:hi=m
 return lo,gain(lo,n,hitloss)
class GroupFit:
 def __init__(self,k,rows,lp,cap):
  self.k=k;self.rows=rows;self.loss=[lp[r.doc][r.line+1] for r in rows];self.cap=cap
  self.cache={};self.scored=0
 def fit(self,r,atoms):
  valid=[i for i,a in enumerate(atoms) if a is not None and len(a)<=self.cap and valid_event(a)]
  h=tuple(i for i in valid if atoms[i]==self.rows[i].y or (not self.rows[i].complete() and atoms[i].startswith(self.rows[i].y)))
  key=(len(valid),h);self.scored+=1
  if key not in self.cache:self.cache[key]=best_gate(len(valid),[self.loss[i] for i in h])
  w,g=self.cache[key]
  if not w:return None,0,0,()
  r=Rule(**{**r.__dict__,'w':w});return r,g-8*len(wire(r)),g,h
 def literals(self):
  rr=self.rows
  for y in sorted({r.y for r in rr if r.complete()}):
   yield self.fit(Rule(0,y0=y),[y]*len(rr))
  # Raw digit substring control, including leading zeros and raw sign.
  for j in range(len(self.k)-1):
   for s in (0,1):
    if s and not self.k[j].endswith(b'-'):continue
    vv=tuple((b'-'+r.raw[j] if s else r.raw[j]) for r in rr)
    for (p,q),_ in hits_numeric(rr,vv).items():
     yield self.fit(Rule(2,sels=((j,s),),p=p,s=q),[p+x+q for x in vv])
  # Strong exact operand tuple memory with independent gate per stored raw tuple;
  # every candidate entry charged own input representation, literal and gate.
  tuples=collections.defaultdict(list)
  for i,r in enumerate(rr):tuples[r.raw].append(i)
  table=[];gross=0.;fullhits=[]
  for raw,ii in sorted(tuples.items()):
   best=None;bn=0.
   for y in sorted({rr[i].y for i in ii if rr[i].complete()}):
    hh=[i for i in ii if rr[i].y==y or not rr[i].complete() and y.startswith(rr[i].y)]
    w,g=best_gate(len(ii),[self.loss[i] for i in hh])
    cost=len(b''.join(bs(x) for x in raw))+1+len(bs(y));n=g-8*cost
    if w and n>bn:best=(raw,w,y,g,hh);bn=n
   if best:
    raw,w,y,g,hh=best;table.append((raw,w,y));gross+=g;fullhits.extend(hh)
  if table:
   r=Rule(4,table=tuple(table));yield (r,gross-8*len(wire(r)),gross,tuple(sorted(fullhits)))
  # Literal conditional pattern gate: equality of one raw operand to observed string.
  # All such gates, arbitrary paired literal surfaces, no numerical computation.
  for j in range(len(self.k)-1):
   for x in sorted({r.raw[j] for r in rr}):
    bv=tuple(int(r.raw[j]==x) for r in rr)
    for y0,y1 in self.surface_pairs(bv):
     yield self.fit(Rule(5,arg=j,literal=x,y0=y0,y1=y1),[y1 if v else y0 for v in bv])
 def surface_pairs(self,vv):
  a=[sorted({r.y for r,v in zip(self.rows,vv) if v==i and r.complete()}) for i in (0,1)]
  for x,y in itertools.product(*a):
   if x!=y:yield x,y
 def computations(self):
  rr=self.rows
  for pr in programs(self.k,rr,self.cap):
   if pr.type=='n':
    for (p,q),ii in hits_numeric(rr,pr.vals).items():
     if pr.op!='copy':
      a,b,c,nc=distinct_support(rr,pr.vals,ii)
      if min(a,b,c)<2 or not nc:continue
     atoms=[None if x is None else p+x+q for x in pr.vals]
     r=Rule(1,op=pr.op,sels=pr.sels,p=p,s=q)
     yield ('literal' if pr.op=='copy' else 'numeric'),self.fit(r,atoms)
   else:
    # Every observed paired surface, not the cheap preflight's top-two count support.
    for y0,y1 in self.surface_pairs(pr.vals):
     ii=[i for i,(r,v) in enumerate(zip(rr,pr.vals)) if v is not None and r.complete() and r.y==(y1 if v else y0)]
     if len({rr[i].vals for i in ii})<2 or not any(rr[i].y.strip() not in rr[i].x for i in ii):continue
     atoms=[None if v is None else y1 if v else y0 for v in pr.vals]
     yield 'boolean',self.fit(Rule(3,op=pr.op,sels=pr.sels,y0=y0,y1=y1),atoms)
def take(a,b):
 # Fit score first, then smaller wire on exact numerical tie, then canonical wire.
 if not b[0]:return a
 if not a[0]:return b
 if b[1]>a[1] or b[1]==a[1] and (len(wire(b[0])),wire(b[0]))<(len(wire(a[0])),wire(a[0])):return b
 return a
def describe(k,rr,r,gross,hits,cap):
 type_name=['literal','numeric','rawcopy','bool','lookup','literal_gate'][r.typ]
 a=[]
 for i in hits:
  row=rr[i];v=operation(r.op,argvalues(k,row.raw,r.sels),cap) if r.typ==1 else None
  a.append((row.vals,row.y,v,row.x))
 return dict(key_sha=hashlib.sha256(keybytes(k)).hexdigest(),type=type_name,op=r.op,sels=r.sels,w=r.w,
  wire=len(keybytes(k))+len(wire(r)),group_rows=len(rr),hits=len(hits),distinct_hit_inputs=len({x[0] for x in a}),
  distinct_hit_lines=len({x[1] for x in a}),novel_numeric_value_hits=sum(x[2] is not None and x[2] not in x[3] for x in a),
  novel_complete_line_surface_hits=sum(x[1].strip() not in x[3] for x in a),
  gross_gain_bits=gross,net_bits=gross-8*(len(keybytes(k))+len(wire(r))))
def replay(bg,docs,bank,cap,precomputed=None):
 base, lp=precomputed if precomputed is not None else bg.line_losses(docs);diff=0.;active=hit=0;pertype=collections.Counter()
 for ix,d in enumerate(docs):
  for i,(x,y,c,_a,_b) in enumerate(event_parts(d)):
   k,raw=parse(x);r=bank.get(k)
   if not r:continue
   a,w=trigger(r,k,raw,cap)
   if not w:continue
   h=a==y or not c and a.startswith(y)
   g=la(LM[w],LW[w]+lp[ix][i]) if h else LM[w]
   diff+=g;active+=1;hit+=int(h);pertype[(r.typ,'active')]+=1;pertype[(r.typ,'hit')]+=int(h)
 return dict(base_bits=base,model_bits=base-diff,gain_bits=diff,active_pairs=active,hit_pairs=hit,
  per_type={f'{a}:{b}':c for (a,b),c in pertype.items()})
def main(path,output,timecap):
 start=time.monotonic();fit,_=source(path);sys.set_int_max_str_digits(max(4300,max(map(len,fit))))
 _,eligible,stats=prepare(fit);cap=stats['max_record_bytes'];sys.set_int_max_str_digits(max(4300,8*cap+2))
 print(json.dumps({'fit_hash':digest(fit),'fit_bytes':sum(map(len,fit)),'stats':stats}),flush=True)
 t=time.monotonic();bg=WB.fit(fit,4);bgwire=bg.wire();open(output+'.wb','wb').write(bgwire)
 base,lp=bg.line_losses(fit)
 prep=time.monotonic()-t
 print(json.dumps({'background_wire':len(bgwire),'base_train_bits':base,'prep_sec':prep,'contexts':[len(a) for a in bg.tables],
  'background_sha':hashlib.sha256(bgwire).hexdigest()}),flush=True)
 deadline=time.monotonic()+timecap;entries=[[],[],[]];scored=cache=0;groupcount=0;timed=False
 keys=sorted(eligible,key=lambda k:(-len({r.vals for r in eligible[k]}),len(k),k))
 for k in keys:
  if time.monotonic()>=deadline:timed=True;break
  empty=(None,0.,0.,());lit=num=boo=empty;f=GroupFit(k,eligible[k],lp,cap)
  for z in f.literals():lit=take(lit,z)
  for typ,z in f.computations():
   if typ=='literal':lit=take(lit,z)
   elif typ=='numeric':num=take(num,z)
   else:boo=take(boo,z)
  num=take(num,lit);all_=take(boo,num)
  for j,z in enumerate((lit,num,all_)):
   r,net,g,h=z
   if r is not None:entries[j].append((k,r,net,g,h))
  scored+=f.scored;cache+=len(f.cache);groupcount+=1
 # Joint front-coded router exact global path DP, no free keys.
 out=[];front_cache={}
 for j,es in enumerate(entries):
  fs,front_obj=choose_front(es,front_cache);fb=bankwire({k:r for k,r,n,g,h in fs},cap,'front')
  assert abs(sum(g for k,r,n,g,h in fs)-8*len(fb)-front_obj)<1e-6*(1+abs(front_obj))
  flat=[x for x in es if x[2]>8*len(keybytes(x[0]))]
  flat_obj=sum(n-8*len(keybytes(k)) for k,r,n,g,h in flat)-96 if flat else 0.
  if flat_obj<=0:flat=[];flat_obj=0.
  lb=bankwire({k:r for k,r,n,g,h in flat},cap,'flat')
  assert abs(sum(g for k,r,n,g,h in flat)-8*len(lb)-flat_obj)<1e-6*(1+abs(flat_obj))
  if (flat_obj,-len(lb))>(front_obj,-len(fb)):selected,obj,b,mode=flat,flat_obj,lb,'flat'
  else:selected,obj,b,mode=fs,front_obj,fb,'front'
  bank={k:r for k,r,n,g,h in selected};gains=sum(g for k,r,n,g,h in selected)
  rowsout=[describe(k,eligible[k],r,g,h,cap) for k,r,n,g,h in selected]
  name=['literal','numeric','all'][j];open(output+'.'+name,'wb').write(b)
  z,c=unpack_bank(b,cap);assert c==cap and z==bank
  r=replay(bg,fit,z,cap,(base,lp))
  assert abs(r['gain_bits']-gains)<1e-6*(1+abs(gains)),(r['gain_bits'],gains)
  out.append({'name':name,'wire_bank':len(b),'wire_total_bg_plus_bank':len(bgwire)+len(b),'sha':hashlib.sha256(b).hexdigest(),
   'n_rules':len(bank),'replay':r,'net_bits_minus_bank':r['gain_bits']-8*len(b),'rule_summary':rowsout,'bank_b64':base64.b64encode(b).decode(),
   'router_encoding':mode,'flat_key_net_bits':flat_obj,'flat_key_rules':len(flat),'front_dp_rules':len(fs),
   'optimistic_free_router_body_net_bits':sum(max(0.,n) for k,r,n,g,h in es),'front_dp_numeric_net':front_obj})
 result={'phase':'FIT','models':out,'background_sha':hashlib.sha256(bgwire).hexdigest(),'fit_hash':digest(fit),
  'background_wire':len(bgwire),'group_count':groupcount,'timed_incomplete':timed,'candidate_scores':scored,'score_cache_keys':cache,
  'cap':cap,'front_cost_cache_keys':len(front_cache),'full_wall_sec':time.monotonic()-start,'peak_rss_kb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 with open(output+'.result.json','w') as f:json.dump(result,f,sort_keys=True)
 mini={**result,'models':[{**{k:v for k,v in m.items() if k not in ('bank_b64','rule_summary')},
   'type_counts':dict(collections.Counter(x['type'] for x in m['rule_summary'])),
   'numerical_rules':[x for x in m['rule_summary'] if x['type']=='numeric' and x['op']!='copy']} for m in out]}
 print(json.dumps(mini,sort_keys=True),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],float(sys.argv[3]))
