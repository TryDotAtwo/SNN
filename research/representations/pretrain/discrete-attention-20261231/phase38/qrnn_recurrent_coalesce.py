"""Exact multi-candidate recurrent transitions grouped by whole prestate and
effective edited gate. All candidates retain their own state and score."""
import sys,time,json,hashlib,collections
from pathlib import Path
import numpy as np
import qrnn as Q
from qrnn_recurrent_threshold import baseline
def step_override(net,h,x,j,g):
 az=net.af[0].run(h,x);ar=net.af[1].run(h,x)
 u=Q.gate(az,net.af[0].S);u[:,j]=g;r=Q.gate(ar,net.af[1].S)
 rh=Q.round_scale(r*h,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
 an=net.af[2].run(rh,x);n=Q.round_scale(an,net.af[2].S,Q.SH,-Q.QH,Q.QH)
 H=Q.round_scale((Q.DG-u)*h+u*n,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
 oo=net.out.run(H);lg=Q.round_scale(oo,net.out.S,0);return H,lg
def scorehash(s):
 d=json.dumps([s.S,sorted(s.Z.items())],separators=(',',':'));return hashlib.sha256(d.encode()).hexdigest()
def main(cp,raw,rank,prior,out):
 st=time.perf_counter();cp=Path(cp).read_bytes();raw=Path(raw).read_bytes();net=Q.Net(cp);x,y=Q.ids(raw,net.a)
 P,H,N,A,Z,L,S=baseline(net,x,y);prep=time.perf_counter()-st
 r=json.loads(Path(rank).read_text());tensor,i,j=r['tensor'],r['i'],r['j'];assert tensor in [0,3,6]
 orig=net.q[tensor][0];old=int(orig[i,j]if tensor!=6 else orig[j]);V=[v for v in range(-7,8)if v!=old];D=len(V)
 sc=net.q[tensor][1];oldscale=sc+(Q.SH if tensor==3 else 0);sa=net.af[0].S
 c0=(1<<(sa-oldscale));coeff=((x==i)if tensor==0 else P[:,:,i]if tensor==3 else np.ones(x.shape,np.int64)).astype(np.int64)*c0
 es=net.q[0][1];ws=net.q[3][1]+Q.SH;bs=net.q[6][1];assert min(sa-es,sa-ws,sa-bs)>=0
 E=net.q[0][0][:,j]*(1<<(sa-es));W=net.q[3][0][:,j]*(1<<(sa-ws));B=net.q[6][0][j]*(1<<(sa-bs))
 # All variant marks relative to common exact baseline state.
 marks=[]
 for v in V:
  u=Q.gate(A[:,:,j]+coeff*(v-old),sa)
  HH=Q.round_scale((Q.DG-u)*P[:,:,j]+u*N[:,:,j],Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH);marks.append(HH!=H[:,:,j])
 marks=np.asarray(marks);state=np.broadcast_to(P[0],(D,)+P[0].shape).copy();prev=np.zeros((D,x.shape[1]),bool)
 counters=[collections.Counter(S.Z)for _ in V];targets=[S.S]*D;active=np.zeros(D,np.int64);total_unique=0;total_ungrouped=0;groups_time=0.;transition_time=0.;update_time=0.
 for k,(xt,yt) in enumerate(zip(x,y)):
  cand,doc=np.nonzero(prev|marks[:,k]);active+=np.bincount(cand,minlength=D)
  nxt=np.broadcast_to(H[k],(D,)+H[k].shape).copy();is_diff=np.zeros_like(prev)
  if len(cand):
   ta=time.perf_counter();h=state[cand,doc];xx=xt[doc];dd=np.asarray(V,dtype=np.int64)[cand]-old
   az=h@W+E[xx]+B;coef=((xx==i)if tensor==0 else h[:,i]if tensor==3 else np.ones(len(h),np.int64)).astype(np.int64)*c0
   u=Q.gate(az+coef*dd,sa)
   # Actual complete state, input, and effective gate coordinate define
   # identical one-step output law even for different candidate labels.
   key=np.ascontiguousarray(np.concatenate([h.astype('i1').view('u1'),xx.astype('<u2').view('u1').reshape(-1,2),u.astype('u1')[:,None]],axis=1))
   key=key.view('V'+str(key.shape[1])).ravel();_,idx,inv=np.unique(key,return_index=True,return_inverse=True);groups_time+=time.perf_counter()-ta
   ta=time.perf_counter();hh,lg=step_override(net,h[idx],xx[idx],j,u[idx]);transition_time+=time.perf_counter()-ta
   ta=time.perf_counter();ns=hh[inv];nxt[cand,doc]=ns;is_diff[cand,doc]=np.any(ns!=H[k,doc],axis=1)
   rz,_=Q.partition(lg[inv],yt[doc]);lgr=lg[inv];rr=lgr[np.arange(len(doc)),yt[doc]]-lgr.min(axis=1)
   for z in range(D):
    sel=cand==z
    if not np.any(sel):continue
    rows=doc[sel];counters[z].subtract(map(int,Z[k,rows]));counters[z].update(map(int,rz[sel]));targets[z]+=int(rr[sel].sum())-int(L[k,rows].sum())
   update_time+=time.perf_counter()-ta;total_unique+=len(idx);total_ungrouped+=len(cand)
  state=nxt;prev=is_diff
 results=[];best=S;bestv=old;bestscore=None
 oldr={z['v']:z for z in (json.loads(l)for l in Path(prior).read_text().splitlines())if z['type']=='CANDIDATE'}
 for k,v in enumerate(V):
  assert all(a>=0 for a in counters[k].values());s=Q.Score();s.N=S.N;s.S=targets[k];s.Z=+counters[k];assert sum(s.Z.values())==S.N
  gain=S.bits()-s.bits();sign=Q.cmp(s,S);vs=Q.cmp(s,best)
  if vs>0:best=s;bestv=v;bestscore=s
  a=oldr[v];assert int(active[k])==a['active_rows'] and sign==a['exact_vs_old'] and abs(gain-a['gain_bits'])<=1e-6
  results.append(dict(v=v,active_rows=int(active[k]),gain_bits=gain,exact_vs_old=sign,score_sha=scorehash(s)))
 oldresult=json.loads(Path(prior).read_text().splitlines()[-1]);assert bestv==oldresult['best_v']
 bestcp=[(a.copy(),s)for a,s in net.q];p=bestcp[tensor][0]
 if tensor!=6:p[i,j]=bestv
 else:p[j]=bestv
 bestcp=Q.pack(net.a,net.h,bestcp)
 assert hashlib.sha256(bestcp).hexdigest()==oldresult['cp_sha']
 before_check=time.perf_counter()-st
 full=Q.fullscore(Q.Net(bestcp),x,y);assert full.Z==best.Z and full.S==best.S
 res=dict(all_candidates=results,candidates=len(V),ungrouped_active=total_ungrouped,unique_transitions=total_unique,group_seconds=groups_time,transition_seconds=transition_time,score_update_seconds=update_time,baseline_seconds=prep,pre_direct_seconds=before_check,complete_seconds=time.perf_counter()-st,best_v=bestv,exact_chosen_direct_parity=True,prior_display_and_sign_parity_all=True)
 Path(out).write_text(json.dumps(res,indent=2));print(json.dumps({k:v for k,v in res.items()if k!='all_candidates'}))
if __name__=='__main__':main(*sys.argv[1:])
