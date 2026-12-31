"""One prospectively selected independent raw text+record source evaluation.
No training or architecture selection by these scores.
"""
import math,json,gzip,base64,hashlib,time,pathlib
from collections import defaultdict
from mixed_native_deploy import unpack
from mixed_native_lm import proposals,base_arrays,ratios
from native_em import score
from native_renewal import graph,graph_score
from shared_template import TemplateModel
from shared_template_exact import decode as exact_template_decode
from gsm_arithmetic_deploy import Cursor
from exact_repr_delta import pack as delta_pack
from pretrain_record_objects_offer import Offer
def getcp(name):
 w=pathlib.Path(name).read_bytes();return dict(name=name,sha=hashlib.sha256(w).hexdigest(),bytes=len(w)),w
def run():
 t=time.perf_counter();meta=json.load(open('fresh_transfer_sources.json'))
 b=pathlib.Path('fresh_gutenberg84.bin').read_bytes();assert hashlib.sha256(b).hexdigest()==meta['gutenberg']['sha256']
 D=[(0,b[i:i+4096]) for i in range(0,len(b),4096)]
 with gzip.open('fresh_record2024.json.gz','rt') as f:D.extend((1,base64.b64decode(x)) for x in json.load(f))
 assert sum(len(d) for s,d in D if s==1)==meta['retrosheet']['selected_bytes']
 # Freeze all relevant existing models before any scoring. Evaluate no more than once.
 arms=[]
 for name,kind in [('EM_off.bin','off'),('EM_initial.bin','common'),('RENEWAL_0.bin','renewal'),('shared_template_initial.bin','common'),('shared_template_candidate.bin','template')]:
  m,w=getcp(name);arms.append((m,kind,w))
 if pathlib.Path('native_em_freeze.json').exists():
  m,w=getcp('EM_trained.bin')
  f=json.load(open('native_em_freeze.json'));assert m['sha']==f['trained']['sha'];arms.append((m,'common',w))
 freeze={'sources':meta,'arms':[dict(m,kind=k) for m,k,w in arms],'docs':{s:sum(x==s for x,d in D) for s in (0,1)}}
 assert not pathlib.Path('fresh_transfer_result.json').exists()
 pathlib.Path('fresh_transfer_freeze.json').write_text(json.dumps(freeze,indent=2));print('FROZEN',freeze,flush=True)
 aw=pathlib.Path('gsm_joint.bin').read_bytes();cw=pathlib.Path('gsm_compose.bin').read_bytes();ow=pathlib.Path('record_offer.bin').read_bytes();S=tuple(Offer(ow).delimiters)
 E=[proposals(d,aw,cw,ow) for s,d in D]
 R=[]
 for m,k,w in arms:
  if k=='template':
   r=Cursor(w);r.take(4+3+2);B=exact_template_decode(r.field());z=score(D,E,B,S);wire=m['bytes']
  else:
   B,a,g,o,A,O=unpack(b'MNL1'+w[4:] if k=='renewal' else w);B=B[0]
   if k=='renewal':
    N=0;G=defaultdict(float);Lby=defaultdict(float);nb=defaultdict(int)
    for (s,d),e in zip(D,E):
     L,M=base_arrays(d,B,S=S);v=graph_score(graph(d,L,M,e),a,g,o)
     G[s]+=v;Lby[s]-=L[-1]+v;N+=len(d);nb[s]+=len(d)
    nll=math.fsum(Lby.values());z=dict(nll=nll,native_gain=math.fsum(G.values()),by=dict(Lby),bytes=N,bpb=nll/(N*math.log(2)))
   else:z=score(D,E,B,S,k!='off')
   # exact alternative storage same model law; full price, not claiming more speed
   r=Cursor(w);r.take(4+3+(2 if k!='off' else 0));old_base=r.field()
   delta=delta_pack(B,4);wire=m['bytes']-len(old_base)+len(delta) # changed field length
   from gsm_raw_arithmetic import uv
   wire+=len(uv(len(delta)))-len(uv(len(old_base)))
  row={**m,'kind':k,'exact_code_bytes':min(m['bytes'],wire),'nll':z['nll'],'bpb':z['bpb'],'native_gain':z['native_gain'],'by_nll':z['by'],'by_bpb':{s:z['by'][s]/(sum(len(d) for x,d in D if x==s)*math.log(2)) for s in (0,1)},'priced_nats':z['nll']+min(m['bytes'],wire)*8*math.log(2)}
  R.append(row);print(row,flush=True)
 pathlib.Path('fresh_transfer_result.json').write_text(json.dumps({'freeze':freeze,'results':R,'seconds':time.perf_counter()-t},indent=2))
if __name__=='__main__':run()
