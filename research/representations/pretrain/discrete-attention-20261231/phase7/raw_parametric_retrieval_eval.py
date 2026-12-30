
import base64,gzip,time,math,statistics,json,collections
from record_fold_deploy import pack,unpack
from record_fold import trace_bg
from raw_parametric_retrieval_deploy import Decoder,readwire
from raw_parametric_retrieval import pairs_at,resolve,ratio_for,events
def bgorder(ds,K):
 cc=collections.defaultdict(collections.Counter)
 for d in ds:
  h=[256]*K
  for b in d:
   for z in range(K+1):cc[tuple(h[-z:]) if z else ()][b]+=1
   h=(h+[b])[-K:]
 return {k:(sum(v.values()),len(v),v) for k,v in cc.items()}
def trace(bg,d,K):
 h=[256]*K;l=[]
 for b in d:
  n,k,c=bg[()];p=(c[b]+.5)/(n+128)
  for z in range(1,K+1):
   ent=bg.get(tuple(h[-z:]))
   if ent:n,k,c=ent;p=(c[b]+k*p)/(n+k)
  l.append(math.log(p));h=(h+[b])[-K:]
 return l
def score(bg,K,ws,ds):
 nb=sum(map(len,ds));allout={};bgll=math.fsum(sum(trace(bg,d,K)) for d in ds)
 for name,w in ws.items():
  D,a,rate,st=readwire(w);t=time.perf_counter();ss=0.;renacts=0;renhits=0;maxerr=0.;changedgain=0.;docspos=0;emptyinf=0
  for d in ds:
   lp=trace(bg,d,K);sc=Decoder(w);ll=math.fsum(sc.observe(y,l) for y,l in zip(d,lp))
   rr=events(d,D);s=math.fsum(lp);off=0
   for i,r in enumerate(rr):
    n=len(r[0])+(r[1] is not None);p=math.exp(math.fsum(lp[off:off+n]));off+=n
    e=0 if a=='literal' else 1;src=resolve(pairs_at(rr,i,st),[e])[e]
    rho,used,m,mhit=ratio_for(src,r,p,a)
    gain=math.log1p(rate*(rho-1));s+=gain
    if m:renacts+=1;renhits+=mhit>0;changedgain+=gain
    if not r[0]:emptyinf+=gain
   maxerr=max(maxerr,abs(s-ll));docspos+=ll>math.fsum(lp);ss+=ll
  allout[name]=dict(bpb=-ss/nb/math.log(2),gain_nats=ss-bgll,renamed_events=renacts,renamed_hit_events=renhits,all_gain_on_any_renamed_events=changedgain,empty_word_gains=emptyinf,positive_docs=docspos,max_event_replay_error=maxerr,wall_cpu_reference_s=time.perf_counter()-t)
 return dict(nb=nb,documents=len(ds),base_bpb=-bgll/nb/math.log(2),base_packed_bytes=len(pack(bg,b'')),heads=allout)
