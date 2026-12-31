"""Reproducible 2022 internal leave-one-doc-out of genuinely tied addressing+value code.
Includes nuisance source comparisons: past fields at any rank already physically
available in frozen input ring; latest previous field by kind/any, direct
current projections, and all unary key-equijoin last-writes that were present.
"""
import json,math,hashlib,time,base64,resource
from collections import defaultdict
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_codec import pack
from pretrain_record_objects_jointbits import collect,Stats,blockwire
from pretrain_record_objects_valuebits import fit
from pretrain_record_objects_valuebits_deploy import Tree
from pretrain_record_objects_jointbits_deploy import Model
from pretrain_record_objects_compiled import Model as Full
from pretrain_record_objects_fit import unpack as headunpack,gain
from pretrain_record_objects_memory import Memory
from pretrain_value_selector import LN2
HEAD='Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q=='
def assemble(rows,idx):
 p,t=rows[0][:2];S=defaultdict(Stats);terms=set();N=0
 for i in idx:
  _,_,src,T,n,_,_=rows[i];terms.update(T);N+=n
  for k,a in src.items():
   z=S[k];z.C+=a.C;z.U+=a.U;z.reads+=a.reads;z.exact+=a.exact
   for u,x in a.A.items():z.A[u]+=x
 return p,t,S,terms,N
def classify(p):
 return p[0]!=3 or p[2]==0 or p[4]==0
def train(bundle,L):
 p0,sites,S,T,N=bundle
 A={t:[None]*((L-1).bit_length()+1) for t in ('union','general_object','nuisance','old','zero')}
 for p,st in S.items():
  where=['union','nuisance' if classify(p) else 'general_object']+(['old'] if p==p0 else [])+(['zero'] if st.exact==0 else [])
  vals=fit(st.A,T,L)
  for b,e in enumerate(vals):
   tree=bytes.fromhex(e['wire_hex']);w=blockwire(sites,p,tree);g=e['raw_gain_nats']+st.C;n=g-8*LN2*len(w);a=(n,-len(w),tuple(-u for u in p),p,g,w,tree)
   for k in where:
    old=A[k][b]
    if old is None or a[:3]>old[:3]:A[k][b]=a
 return A
def heldout(record,trained):
 S=record[2];out={}
 for k,items in trained.items():
  q=[]
  for a in items:
   if a is None or a[0]<=0:q.append(0.);continue
   n,minus,_,p,g,w,t=a;s=S.get(p)
   q.append(0. if s is None else s.C+math.fsum(s.A.get(u,0.) for u in Tree(t).leaves))
  out[k]=q
 return out
def run():
 t=time.monotonic();D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);head=base64.b64decode(HEAD);bb=pack(bg);u=time.monotonic()
 R=[collect([d],bg,head,lexical_control=True) for d in D];B=assemble(R,range(len(R)));v=time.monotonic()
 # 0..6 bits fixed from prior frozen joint study (old tied program's 39 distinct FIT values plus escape).
 L=64;O=train(B,L);N=len(D)
 folds=[heldout(R[i],train(assemble(R,(k for k in range(N) if k!=i)),L)) for i in range(N)]
 summary={k:[] for k in O}
 for k,items in O.items():
  for b,a in enumerate(items):
   net,negwire,_,p,g,w,t=a
   summary[k].append(dict(bits=b,program=list(p),fit_score_nats=g,net_after_wire=net,wire_B=-negwire,optional_active=net>0,loo_nats=sum(x[k][b] for x in folds),deploy_wire_hex=w.hex()))
 checks=[]
 for b in (3,4):
  a=O['union'][b];net,negwire,_,p,g,w,tree=a;d=D[0];origp,sites=B[:2];sites=dict(sites);oldh=headunpack(head);mem=Memory(bg);oldgain=0.
  for ctx,pre,y,c,lp,m in bg.events(d):
   if ctx in sites:
    p0,j=oldh[ctx];v0,_=mem.read(p0,pre);oldgain+=gain(lp,v0,y,c,j)
   if c:
    mem.field(y)
    if m==10:mem.record(pre+(y,))
  loc=R[0][2].get(p);expected=loc.C+sum(loc.A.get(u,0.) for u in Tree(tree).leaves) if loc else 0.
  U=Model(bb,head,w);V=Full(bb,head);delta=U.logp(d)-V.logp(d)-expected+oldgain
  assert abs(delta)<1e-7,(delta,expected,oldgain);checks.append([b,len(d),delta,len(U.mem.codetab),len(U.mem.bitdata.data)])
 return dict(train_2022_only=True,docs=N,fields=B[-1],candidate_count=len(B[2]),compared_unkeyed_or_bounded_sites=sum(classify(p) for p in B[2]),genuinely_variable_address_grammar=sum(not classify(p) for p in B[2]),stats_s=v-u,fit_loo_and_checks_s=time.monotonic()-v,process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,summary=summary,checks=checks)
if __name__=='__main__':print(json.dumps(run(),separators=(',',':')))
