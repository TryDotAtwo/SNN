"""Persistent low-bit context predictor. Exact code and frozen rational law.
FIT uses source categorical paid-loss proposals; no test counts are updated."""
from pathlib import Path
from fractions import Fraction
from raw_lexical_odds import put,get
import json,numpy as np,math,time,hashlib,resource,zlib
V=256
def rowwire(c,weights):
 return put(len(c))+c+put(len(weights))+b''.join(bytes([y])+put(u)for y,u in weights)
def wire(rows,compress=False):
 b=b'FNG1'+put(len(rows))+b''.join(rowwire(c,r)for c,r in sorted(rows.items(),key=lambda x:(len(x[0]),x[0])))
 z=b'\x01'+zlib.compress(b,9);plain=b'\x00'+b
 return min((plain,z),key=lambda x:(len(x),x))if compress else plain
def read(z):
 b=z[1:]if z[0]==0 else zlib.decompress(z[1:]);assert b[:4]==b'FNG1';n,p=get(b,4);rows={}
 for _ in range(n):
  d,p=get(b,p);c=b[p:p+d];p+=d;m,p=get(b,p);r=[]
  for _ in range(m):y=b[p];u,p=get(b,p+1);r.append((y,u))
  assert c not in rows and len(dict(r))==len(r) and all(u>0 for y,u in r);rows[c]=tuple(r)
 assert p==len(b);return rows
def learn_row(q,ys,n,d):
 # q is already fixed suffix prediction; common parent-reserve total one.
 old=float(np.dot(n,-np.log2(q[ys])));best=None;g=1
 while True:
  u=n//g;keep=u>0;r=tuple((int(y),int(v))for y,v in zip(ys[keep],u[keep]));s=int(u.sum())
  if s:
   fee=len(put(d))+d+len(put(len(r)))+sum(1+len(put(v))for y,v in r)
   loss=float(np.dot(n,np.log2(s+1)-np.log2(u+q[ys])))
   paid=old-loss-8*fee
   if best is None or paid>best[0]:best=(paid,r,loss,s)
  if g>int(n.max()):break
  g*=2
 return old,best
def train():
 t=time.monotonic();md=json.load(open('phase123_wikitext_train_meta.json'));raw=Path('phase123_wikitext_train.raw').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==md['sha'] and md['offsets'][0]==0 and md['offsets'][-1]==len(raw)
 docs=[raw[a:b]for a,b in zip(md['offsets'],md['offsets'][1:])]
 N=sum(map(len,docs));W=np.concatenate([np.frombuffer(x,dtype=np.uint8)for x in docs]);age=np.concatenate([np.arange(len(x),dtype=np.int32)for x in docs])
 # Measured same-source baseline FIT cost per byte determines affordable work allowance.
 old=json.load(open('phase79_pg244_ppm_result.json'));budget=old['full_seconds']*N/248996;mem=old['AS_cap']
 rows={};Qs=[np.full(V,1/V,np.float64)];src_nll=8.*N;plain_bytes=1+4+len(put(0));history=[];lineage=[]
 counts=np.bincount(W,minlength=V);ys=np.flatnonzero(counts);n=counts[ys];base,b=learn_row(Qs[0],ys,n,0)
 if b and b[0]>0:
  r=b[1];q=Qs[0].copy()
  for y,u in r:q[y]+=u
  q/=b[3]+1;Qs.append(q);rows[b'']=r;src_nll-=base-b[2];root=1
 else:root=0
 pos=np.arange(N,dtype=np.int32);groups=np.zeros(N,np.int32);fallback=np.array([root],np.int32);prune=np.array([False]);depth=0
 def context(level,g):
  a=bytearray()
  for j in range(level-1,-1,-1):
   pa,lb=lineage[j];a.append(int(lb[g]));g=int(pa[g])
  # start at longest leftmost extension, append successively more recent suffix bytes.
  return bytes(a)
 while len(pos) and time.monotonic()-t<budget:
  depth+=1
  active=(age[pos]>=depth)&(~prune[groups]);pos=pos[active];groups=groups[active]
  if not len(pos):break
  # Exact context identity pair (suffix class, preceding byte), no hash collision.
  key=(groups.astype(np.uint64)<<8)|W[pos-depth]
  uniq,inv=np.unique(key,return_inverse=True);groups=inv.astype(np.int32);parent=(uniq>>8).astype(np.int32);left=(uniq&255).astype(np.uint8);lineage.append((parent,left))
  G=len(uniq);pair=groups.astype(np.uint64)*V+W[pos];p,cnt=np.unique(pair,return_counts=True);gids=(p//V).astype(np.int32);ys=(p%V).astype(np.uint8);off=np.searchsorted(gids,np.arange(G+1,dtype=np.int32));fallback=fallback[parent].copy();prune=np.ones(G,bool)
  # Actual state capacity bound from arrays+probability tables, not claim total RSS.
  named=W.nbytes+age.nbytes+pos.nbytes+groups.nbytes+uniq.nbytes+inv.nbytes+pair.nbytes+p.nbytes+cnt.nbytes+gids.nbytes+ys.nbytes+off.nbytes+sum(a.nbytes+b.nbytes for a,b in lineage)+len(Qs)*V*8
  if named>mem:history.append({'depth':depth,'unresolved':'named capacity'});break
  selected=0;level_gain=0.;potential=0.;processed=0
  for g in range(G):
   if time.monotonic()-t>=budget:break
   i,j=off[g],off[g+1];sy=ys[i:j];sn=cnt[i:j];q=Qs[int(fallback[g])]
   before=float(np.dot(sn,-np.log2(q[sy])))
   # Any retained nonempty deeper row has at least one code record. This safe
   # loss ceiling applies to additive uncompressed physical row code only.
   minfee=8*(len(put(depth))+depth+len(put(1))+2)
   if before<=minfee:processed+=1;continue
   before,b=learn_row(q,sy,sn,depth)
   if b and b[0]>0:
    c=context(depth,g);assert len(c)==depth and c not in rows
    r=b[1];fee=len(rowwire(c,r));after=b[2];assert abs((before-after-8*fee)-b[0])<1e-5
    v=q.copy()
    for y,u in r:v[y]+=u
    v/=b[3]+1
    if named+V*8>mem:break
    Qs.append(v);fallback[g]=len(Qs)-1;rows[c]=r;src_nll-=before-after;level_gain+=b[0];selected+=1;named+=V*8;before=after
   minchild=8*(len(put(depth+1))+depth+1+len(put(1))+2)
   if before>minchild:prune[g]=False;potential+=before
   processed+=1
  z=wire(rows);Path('phase123_wikitext_frozen_context_current.bin').write_bytes(z)
  entry={'depth':depth,'groups':G,'processed':processed,'active_positions':len(pos),'selected_new_rows':selected,'retained_groups':int(np.count_nonzero(~prune)),'potential_bound_sum':potential,'level_paid_gain':level_gain,'total_source_NLL':src_nll,'plain_code_bytes':len(z),'source_paid_NLL':src_nll+8*len(z),'seconds':time.monotonic()-t,'named':named,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
  history.append(entry);print(entry,flush=True)
  Path('phase123_wikitext_training_partial.json').write_text(json.dumps({'scope':'FIT only greedy source-paid additive row selection, incomplete deeper if time/cap','source_bytes':N,'budget_s':budget,'history':history},indent=2))
  if processed<G:break
 z=wire(rows,True);q=read(z);assert q==rows;Path('phase123_wikitext_frozen_context_selected.bin').write_bytes(z)
 out={'scope':'WikiText-2 raw-v1 heading-defined source FIT only, persistent frozen counts, additive plain-code source selection with compressed wire option, no global optimum or fresh test','source_bytes':N,'docs':len(docs),'rows':len(rows),'max_depth':max(map(len,rows),default=0),'source_raw_NLL':src_nll,'source_bpb':src_nll/N,'plain_code_bytes':len(wire(rows)),'physical_code_bytes':len(z),'source_paid_bpb':(src_nll+8*len(z))/N,'sha':hashlib.sha256(z).hexdigest(),'seconds':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'history':history}
 Path('phase123_wikitext_training_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='history'},flush=True)
def exact_score(rows,raw):
 D=max(map(len,rows),default=0);tab={c:(dict(r),sum(u for y,u in r))for c,r in rows.items()};loss=0.
 for i,y in enumerate(raw):
  p=Fraction(1,V)
  for d in range(min(D,i)+1):
   c=raw[i-d:i]if d else b''
   if c in tab:
    r,n=tab[c];p=(p+r.get(y,0))/(n+1)
  loss+=math.log2(p.denominator)-math.log2(p.numerator)
 return loss
if __name__=='__main__':train()
