"""General arbitrary-length source marker endpos quotient, no marker length cap.
At fixed independent trim/capture policy, equal source endpos class gives the
same source captures; choose shortest physical literal. Future law may differ.
Exact compatible mass ledger dedup (not identical directed enclosures).
"""
from mixed_frame_phase73_discover import module_cps,prefilter
from mixed_frame_phase73_model import *
from marker_index import MarkerIndex,Refuse
from time import perf_counter
from hashlib import sha256
from pathlib import Path
import numpy as np,json,sys

def support(M):
 if isinstance(M,NL):return frozenset(w[0]for w in M.A)
 G=M.numeric.G if isinstance(M,Composition)else M.G;return frozenset(G.D)|({G.sign}if G.sign is not None else set())
def exactwire(A):
 z=bytearray(put(len(A)))
 for i,T in A:
  z+=put(i)+put(len(T))
  for (k,c),v in sorted(T.items()):z+=put(k)+put(c)+put(v.numerator)+put(v.denominator)
 return bytes(z)

def scan_rule(raw,E,r,M,cache,S,deadline):
 # A first-byte support pass can exclude every no-compatible-native rule
 # without constructing the whole active zero-match ledger.
 good=False
 for i,c in captures(raw,E,r.trim,r.mode,arity(M)):
  if perf_counter()>=deadline:raise Refuse('capture offer deadline')
  if i>=len(raw)or raw[i]not in S or not prefilter(M,c,r.app):continue
  k=(r.module,r.app,c)
  if k not in cache:cache[k]=native(M,c,r.app)
  L=cache[k]
  if L is not None and native_match(raw,i,L):good=True;break
 if not good:return None
 A=[];matched=0;mass=F(0)
 for i,c in captures(raw,E,r.trim,r.mode,arity(M)):
  if perf_counter()>=deadline:raise Refuse('capture offer deadline')
  if i>=len(raw)or not prefilter(M,c,r.app):continue
  k=(r.module,r.app,c)
  if k not in cache:cache[k]=native(M,c,r.app)
  L=cache[k]
  if L is None:continue
  T=native_match(raw,i,L);A.append((i,T));matched+=bool(T);mass+=sum(T.values())
 assert matched>0;return A,matched,mass

if __name__=='__main__':
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();mods=module_cps();M=tuple(map(read_module,mods));S=tuple(map(support,M));U=set().union(*S);B=Path('clutrr_phase72_raw_ppm_copy.bin').read_bytes();N=len(raw);budget=83.846*N/Path('clutrr_phase68_fit.raw').stat().st_size;end=t+budget;mem=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;tariff=tuple(int(i<N and raw[i]in U)for i in range(N+1));idx=MarkerIndex('./libmarker_index.so',raw,tariff=tariff,memory=mem,seconds=end-perf_counter());print('index',idx.stats,flush=True)
 # Compact actual arrays of class IDs/priorities, not all substring strings.
 cap=idx.stats['states'];dtype=np.dtype([('state','u4'),('minlen','u4'),('count','u8'),('support','i8')]);need=cap*dtype.itemsize;assert need+N+idx.stats['named_retained']<=mem;A=np.empty(cap,dtype=dtype);n=0
 try:
  for q in idx.scan(output_memory=N,seconds=max(.001,end-perf_counter()),screen=True,price=0,target=0):
   A[n]=(q.state,q.minlen,q.count,q.tariff);n+=1
 except Refuse as e:print('class scan partial',str(e),flush=True)
 A=A[:n];I=np.lexsort((A['state'],A['minlen'],-A['support']));print('classes',n,idx.scan_stats,'index seconds',perf_counter()-t,flush=True)
 # Fixed independent trim offer from prior observed single-byte stage,
 # not a marker-length restriction. Exclude already offered minlen1 class.
 prev=json.load(open('mixed_frame_phase73_byte_rule_result.json')) if Path('mixed_frame_phase73_byte_rule_result.json').exists()else None
 markers_seen=set()
 if prev:
  C=Counter(raw);order=[bytes([x])for x in sorted(C,key=lambda x:(-C[x],x))];count=prev['markers_started']-(not prev['complete']);markers_seen=set(order[:count])
 trims=(0,1);D={};retained=offers=zero=reused=visited=0;metrics=[];complete=True
 for o in I:
  if perf_counter()>=end:complete=False;break
  q=idx.info(int(A[o]['state']));marker=idx.marker(q,q.minlen)
  if marker in markers_seen:continue
  visited+=1;E=idx.ends(q);cache={};m=0
  for trm in trims:
   for mode in (0,1,2):
    for i,v in enumerate(M):
     for app in ((1,2,0)if isinstance(v,NL)else(0,)):
      if perf_counter()>=end:complete=False;break
      r=Rule(i,marker,trm,mode,app);
      try:x=scan_rule(raw,E,r,v,cache,S[i],end)
      except Refuse:complete=False;break
      offers+=1
      if x is None:zero+=1;continue
      a,k,p=x;m+=1;ns=ns_wire(a);ex=exactwire(a);h=sha256(ex).hexdigest();F0=build_frame(B,mods,(r,));cp=F0.wire();prior=D.get(h);rec=dict(marker_hex=marker.hex(),trim=trm,mode=mode,module=i,app=app,active=len(a),matched=k,matched_mass=float(p),bytes=len(cp),exact_ledger_sha=h,ns_sha=sha256(ns).hexdigest(),class_count=q.count,support=q.tariff)
      if prior is not None:
       assert Path(prior['exact']).read_bytes()==ex;reused+=1
       if (len(cp),cp)<(prior['bytes'],Path(prior['path']).read_bytes()):
        Path(prior['path']).write_bytes(cp);rec.update(id=prior['id'],path=prior['path'],nsl=prior['nsl'],exact=prior['exact']);D[h]=rec
      else:
       j=retained;retained+=1;s=f'mixed_frame_phase73_index_rule_{j}';Path(s+'.head').write_bytes(cp);Path(s+'.nsl').write_bytes(ns);Path(s+'.exact').write_bytes(ex);rec.update(id=j,path=s+'.head',nsl=s+'.nsl',exact=s+'.exact');D[h]=rec
     if not complete:break
    if not complete:break
   if not complete:break
  if m:metrics.append(dict(marker_hex=marker.hex(),nonzero=m,count=q.count,support=q.tariff))
  if not complete:break
 O=dict(scope='all arbitrary marker lengths represented by source endpos classes, fixed independent trim0/1 offer, exact observed rational ledger equivalence; budget-limited source class scheduling',index=idx.stats,index_scan=idx.scan_stats,positive_support_classes=n,byte_markers_already_offered=len(markers_seen),classes_started=visited,offers=offers,zero_match_excluded=zero,exact_source_reuses=reused,retained=len(D),complete=complete and bool(idx.scan_stats.get('complete')),seconds=perf_counter()-t,metrics=metrics,candidates=sorted(D.values(),key=lambda x:(-x['matched_mass'],x['bytes'],x['id'])));idx.close();Path('mixed_frame_phase73_index_rule_result.json').write_text(json.dumps(O,indent=2));print({k:v for k,v in O.items()if k not in ('metrics','candidates')},flush=True)
