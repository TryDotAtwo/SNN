"""One-shot fresh raw regional-format and prose transfer, frozen seven arms."""
import math,json,gzip,base64,hashlib,time,pathlib
from collections import defaultdict,Counter
from alllearned_native import rawprep,events,graph,posterior,Native
from alllearned_controls import known_events
from gsm_arithmetic_deploy import Cursor,unpackbase
from native_tz_offers import Sources
def go():
 t=time.perf_counter();meta=json.load(open('alllearned_fresh_sources.json'));D=[]
 with gzip.open('alllearned_fresh_tz.json.gz','rt') as f:
  for m,z in zip(meta['tz'],json.load(f)):
   d=base64.b64decode(z);assert hashlib.sha256(d).hexdigest()==m[2] and len(d)==m[1];D.append((m[0],d))
 d=pathlib.Path('alllearned_fresh_book.bin').read_bytes();assert hashlib.sha256(d).hexdigest()==meta['book']['sha']
 for i in range(0,len(d),4096):D.append(('book',d[i:i+4096]))
 R=json.load(open('alllearned_native_result.json'))['arms'];C=json.load(open('alllearned_controls_result.json'))['arms'];arms=[]
 for r in R:
  path='ALLLEARNED_'+r['arm']+'.bin';w=pathlib.Path(path).read_bytes();assert hashlib.sha256(w).hexdigest()==r['sha'];arms.append({**r,'file':path,'known':False})
 for r in C:
  path='ALLLEARNED_CONTROL_'+r['arm']+'.bin';w=pathlib.Path(path).read_bytes();assert hashlib.sha256(w).hexdigest()==r['sha'];arms.append({**r,'file':path,'known':r['arm'].startswith('known')})
 freeze=dict(sources=meta,arms=[{k:r[k] for k in ('arm','k','wire','sha','file','known')} for r in arms]);pathlib.Path('alllearned_transfer_freeze.json').write_text(json.dumps(freeze,indent=2));assert not pathlib.Path('alllearned_transfer_result.json').exists();print('FROZEN',freeze,flush=True)
 r=Cursor(pathlib.Path('ALLLEARNED_off_.bin').read_bytes());r.take(6);B,o=unpackbase(r.field());assert o==4
 fw=pathlib.Path('learned_native_fst.bin').read_bytes();gw=pathlib.Path('learned_native_fst2.bin').read_bytes();F=Native.load(fw);G=Native.load(gw);TO=Sources(pathlib.Path('learned_native_tz.bin').read_bytes())
 aw=pathlib.Path('gsm_joint.bin').read_bytes();cw=pathlib.Path('gsm_compose.bin').read_bytes()
 N=Counter();stats={r['arm']:defaultdict(float) for r in arms};gains={r['arm']:defaultdict(float) for r in arms};Ecount=Counter()
 for s,d in D:
  P=rawprep(d,B,TO);a=events(d,F,G);b=known_events(d,aw,cw);EA=graph(len(d),a);EB=graph(len(d),b);N[s]+=len(d)
  for p,e,j,g,l in a:Ecount[(s,j)]+=1
  for r in arms:
   k=tuple(r['k']);order=tuple(i-2 for i in range(2,5) if k[i])
   n,l,g=posterior(P,EB if r['known'] else EA,k,order,False)
   stats[r['arm']][s]+=n;gains[r['arm']][s]+=g
 out=[]
 for r in arms:
  nll=math.fsum(stats[r['arm']].values());z=dict(arm=r['arm'],sha=r['sha'],wire=r['wire'],nll=nll,bpb=nll/(sum(N.values())*math.log(2)),by_bpb={s:stats[r['arm']][s]/(N[s]*math.log(2)) for s in N},by_nll=dict(stats[r['arm']]),segment_gain=dict(gains[r['arm']]),priced=nll+r['wire']*8*math.log(2))
  out.append(z);print(z,flush=True)
 pathlib.Path('alllearned_transfer_result.json').write_text(json.dumps(dict(freeze=freeze,bytes=dict(N),events={str(k):v for k,v in Ecount.items()},arms=out,seconds=time.perf_counter()-t),indent=2))
if __name__=='__main__':go()
