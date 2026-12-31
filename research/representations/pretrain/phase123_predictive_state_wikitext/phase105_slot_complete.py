"""Complete disjoint FIT source suffix after actual prefix pilot; exact directed sum."""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,time,resource
from phase105_slot_memory import expose
def p(x):
 m,e=x;return F(m)*F(2)**e
def ep(x,up):
 if not x:return (0,0)
 a=x.numerator;b=x.denominator;assert b&(b-1)==0;d=b.bit_length()-1;k=a.bit_length()-64
 if k>0:m=(a+(1<<k)-1)>>k if up else a>>k;e=k-d
 else:m=a<<(-k);e=k-d
 if m==1<<64:m>>=1;e+=1
 assert 1<<63<=m<1<<64
 return (m,e)
def add(a,b):return (ep(p(a[0])+p(b[0]),False),ep(p(a[1])+p(b[1]),True))
def maxr(a,b):return (max(a[0],b[0],key=p),max(a[1],b[1],key=p))
def run():
 t=time.monotonic();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 w=Path('training_phase102_key0_em_proposal.bin').read_bytes();a=json.load(open('phase105_slot_prefix_result.json'));assert a['source_sha']==m['sha'] and hashlib.sha256(w).hexdigest()==a['writer_sha']
 n=a['raw_bytes'];nd=a['docs'];assert m['offsets'][nd]==n and hashlib.sha256(raw[:n]).hexdigest()==a['raw_sha']
 off=[x-n for x in m['offsets'][nd:]];suffix=raw[n:];mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap']
 # User's five-minute work/agent-check interval supplies an ample explicit
 # deadline after the actual prefix measured ~5.23 s/248809 B.
 s,q=expose('./libslot_memory.so',w,suffix,off,mem,300.)
 x=a['stats'];out={}
 for k in x:
  if k in ('expected','compatible','launches'):out[k]=add(x[k],s[k])
  elif k=='zmax':out[k]=maxr(x[k],s[k])
  elif k in ('max_words','max_active','named'):out[k]=max(x[k],s[k])
  else:out[k]=x[k]+s[k]
 z={'scope':'FIT-only complete disjoint source prefix+suffix, exact directed all-use latent reader derivative, docs reset; prior full deadline unresolved reported separately, source no test','source_sha':m['sha'],'writer_sha':a['writer_sha'],'stats':out,'compatible_by_consumed_length':[add(u,v)for u,v in zip(a['compatible_by_consumed_length'],q)],'prefix_bytes':n,'prefix_docs':nd,'suffix_bytes':len(suffix),'suffix_docs':len(off)-1,'suffix_sha':hashlib.sha256(suffix).hexdigest(),'prefix_elapsed_s':a['elapsed_s'],'suffix_elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 assert out['events']==len(raw) and out['docs']==m['docs']
 Path('phase105_slot_complete_result.json').write_text(json.dumps(z,indent=2));print({k:v for k,v in z.items()if k!='compatible_by_consumed_length'})
if __name__=='__main__':run()
