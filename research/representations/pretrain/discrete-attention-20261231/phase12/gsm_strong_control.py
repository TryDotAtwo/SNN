"""Noncomputed-value control: frozen raw trigger library and learned min/max/copy
plus literal exact tuple tables. No genuinely value-computing operation.
All candidate changes priced by actual whole causal replay.
"""
import sys,time,hashlib,json,math
from collections import defaultdict,Counter
from heapq import merge
from gsm_raw_arithmetic import *
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
def run(fname,bf,cf,jf):
 t=time.perf_counter();D=docload(fname);B,order=unpackbase(open(bf,'rb').read());L=[cumul(d,B,order) for d in D]
 R,by,T=extract(D);_,C=unpackgrammar(open(cf,'rb').read());_,J=unpackgrammar(open(jf,'rb').read());cand={}
 def prop(rule):
  op,b,s,oid,g,v=rule;k=op,b,s,oid
  if oid<6:return
  cid=entry(k,GATES[0],v);ids=by[op]
  if cid in cand:return
  ty='retrieval' if oid==254 else 'constant' if oid==255 else 'native'
  E=score_rows(D,R,L,ids,k,constant=v if oid==255 else None,retr=v if oid==254 else None)
  net,raw,gg=score(E,len(cid));cand[cid]=(net,k,ty,v,E,len(cid))
 for r in C+J:prop(r)
 for op,b,s,oid,g,v in J:
  if oid>=6:continue
  for i in (6,7,8,9):prop((op,b,s,i,g,None))
  keys=defaultdict(list);raws=defaultdict(Counter);vals=Counter()
  for j in by[op]:
   di,i,_,gap,eb,a,z=R[j]
   if not gap.startswith(b):continue
   key=a,z;keys[key].append(j)
   if i+1==len(T[di]):continue
   sc,ec,_=T[di][i+1];p=eb+len(b)
   if (p==sc or (p+1==sc and D[di][p:sc]==b'-')) and D[di][ec:ec+1]==s:
    raw=D[di][p:ec];raws[key][raw]+=1;vals[raw]+=1
  # Strong new candidate tables for actual computed trigger; each entry may be
  # justified even with one observation, actual code and final shared gate.
  table={}
  for key,V in raws.items():
   best=(-math.inf,None)
   for val in V:
    E=score_rows(D,R,L,keys[key],(op,b,s,254),constant=val)
    sz=len(field(str(key[0]).encode())+field(str(key[1]).encode())+field(val))
    net,_,_=score(E,sz)
    if net>best[0]:best=net,val
   if best[0]>0:table[key]=best[1]
  if table:prop((op,b,s,254,g,table))
  # Only potentially profitable constant rules: exact complete-hit upper bound
  # is not asserted for censored cases; use repeated observations as proposal.
  for val,count in vals.items():
   if count>=2:prop((op,b,s,255,g,val))
 print('strong-control candidates',len(cand),flush=True)
 selected=[];chosen=[];keys=set();gross=0.;sz=0
 for net,k,ty,v,E,code in sorted(cand.values(),key=lambda z:-z[0]):
  if net<=0 or k[:2] in keys:continue
  rank=len(chosen);ev=[(di,p,e,rank,ok,lp,0.) for di,p,e,ok,lp,j in E]
  last=-1;end=-1;other=0.;hits=[];miss=0
  for di,p,e,rk,ok,lp,g in merge(*chosen,ev):
   if di!=last:last=di;end=-1
   if p<end:continue
   end=e
   if rank==rk:
    if ok:hits.append(lp)
    else:miss+=1
   else:other+=loss_gain(lp,ok,g)
  if not hits and not miss:continue
  raw,g=opt(hits,miss);total=other+raw
  old=sz+5+len(uv(len(chosen))) if chosen else 0
  new=sz+code+5+len(uv(len(chosen)+1))
  if total-gross<=(new-old)*8*math.log(2):continue
  chosen.append([(di,p,e,rk,ok,lp,g) for di,p,e,rk,ok,lp,_ in ev]);keys.add(k[:2])
  selected.append((k,g,ty,v));gross=total;sz+=code
 gain,N,H,ev=replay_rows(selected,D,R,L);assert abs(gain-gross)<1e-6
 wire=b'GRA1'+bytes([order])+uv(len(selected))+b''.join(entry(k,g,v) for k,g,ty,v in selected)
 open('gsm_control2.bin','wb').write(wire)
 r={'gain':gain,'events':N,'matches':H,'wire_bytes':len(wire),'wire_sha256':hashlib.sha256(wire).hexdigest(),'selected':len(selected),'candidates':len(cand),'seconds':time.perf_counter()-t}
 open('gsm_control2_result.json','w').write(json.dumps(r,indent=2));print(r)
if __name__=='__main__':run(*sys.argv[1:])
