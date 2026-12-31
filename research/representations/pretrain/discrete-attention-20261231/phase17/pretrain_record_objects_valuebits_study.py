"""Frozen-base 2022 INTERNAL leave-one-document-out training of value representation.
The upstream byte estimator and read instruction were already fit on all 30. Do not
call this an independent test of the entire language model or inspect 2023."""
import base64,json,hashlib,math,time,resource
from collections import defaultdict,Counter
import numpy as np
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_codec import pack
from pretrain_record_objects_valuebits import stat,fit
from pretrain_record_objects_valuebits_deploy import Tree,Model
from pretrain_record_objects_valuebits_dictionary import events,rank
from pretrain_record_objects_compiled import Model as Full
HEAD='Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q=='
def run():
 t=time.monotonic();D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);head=base64.b64decode(HEAD);bb=pack(bg);prep=time.monotonic()
 S=defaultdict(float);H=Counter();V=Counter();T=set();per=[]
 for d in D:
  ss,hh,tt,v,ex,meta=stat([d],bg,head)
  for n,x in ss.items():S[n]+=x
  H.update(hh);V.update(v);T.update(tt);per.append((ss,hh,meta))
 vocab=sorted(V);L=1<<len(V).bit_length();mb=(L-1).bit_length();u=time.monotonic();P=events(D,bg,head,vocab);prepdict=time.monotonic()
 complete=fit(S,T,L);f0=rank(P,np.ones(len(P['doc']),dtype=bool),mb);folds=[]
 for i,(ss,hh,meta) in enumerate(per):
  S0={n:x-ss.get(n,0.) for n,x in S.items() if H[n]>hh.get(n,0)};V0=T.intersection(S0);f=fit(S0,V0,L);m=rank(P,P['doc']!=i,mb);rows=[]
  for z,w in zip(f,m):
   e=Tree(bytes.fromhex(z['wire_hex']));g=math.fsum(ss.get(n,0.) for n in e.leaves)
   rows.append((g,z['actual_wire_bytes'],w['off'][1],w['off'][2],w['conditional_other'][1],w['conditional_other'][2],z['leaves']))
  folds.append(rows)
 o=[dict(bits=b,tree_fit_raw_gain=g['raw_gain_nats'],tree_wire=g['actual_wire_bytes'],literal_off_fit_gain=f0[b]['off'][0],literal_off_wire=f0[b]['off'][2],literal_other_fit_gain=f0[b]['conditional_other'][0],literal_other_wire=f0[b]['conditional_other'][2],tree_loo_gain=sum(z[b][0] for z in folds),literal_off_loo_gain=sum(z[b][2] for z in folds),literal_other_loo_gain=sum(z[b][4] for z in folds),tree_gt_literal_other_per_document=sum(z[b][0]>z[b][4]+1e-9 for z in folds),tree_equal_literal_other_per_document=sum(abs(z[b][0]-z[b][4])<=1e-9 for z in folds)) for b,g in enumerate(complete)]
 # Chosen b by first level where comparable or greater than even free-wire optimal exact literals; fixture only.
 checked=[]
 for bi in [0,4,8]:
  e=complete[bi];wire=bytes.fromhex(e['wire_hex']);tree=Tree(wire)
  for d in (D[0],D[-1][:-3],b'unknown,aa,qq\nsub,aa,'):
   ss,hh,tt,v,ev,meta=stat([d],bg,head);pred=math.fsum(ss.get(n,0.) for n in tree.leaves)-meta['full_value_gain_nats'];new=Model(bb,head,wire);old=Full(bb,head);a=old.logp(d);b=new.logp(d);delta=abs((b-a)-pred)
   m=new.mem;assert len(m.coded.data)==(len(m.address)*tree.bits+7)//8 and delta<1e-6,(delta,pred,b-a)
   checked.append(dict(bits=bi,doc_size=len(d),delta_vs_factor=delta,resident_addresses=len(m.address),last_payload_B=len(m.coded.data)))
 return dict(corpus='2022 training panel only',docs=len(D),raw_bytes=sum(map(len,D)),native_reads=len(P['src']),distinct_fitted_values=len(vocab),budget_limit=L,background_matrix_shape=list(P['M'].shape),max_sum_of_dictionary_probabilities=P['sum_probability_max'],curve=o,checks=checked,times=dict(base_including_source=prep-t,leaf_gains=u-prep,strong_control_features=prepdict-u,fit_all_loo_and_deploy=time.monotonic()-prepdict),process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(),separators=(',',':')))
