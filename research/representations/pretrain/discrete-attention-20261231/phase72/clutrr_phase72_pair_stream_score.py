from clutrr_phase72_score import *
if __name__=='__main__':
 t=perf_counter();J=json.load(open('clutrr_phase72_score_result.json'));C=J['baseline'];B=Path(C['path']).read_bytes();raw=Path('clutrr_phase72_fit.raw').read_bytes();M=PACHead.read(Path('clutrr_phase72_pair_stream_selected.head').read_bytes()).replace_base(B);ns=Path('clutrr_phase72_pair_stream_selected.nsl').read_bytes();avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;budget=J['native_seconds'];P=Prepared('./libsemantic_shared_renewal_io.so',raw,C['depth'],C['capacity'],C['K'],C['a'],C['b'],avail,budget);end=perf_counter()+budget;R=[];best=None;N,_=nsl_counts(ns);m=attr(M,gate=(1,1));fee0=len(m.wire())-len(B);U=logS(P.oracle(ns,fee0,end-perf_counter())['relative_paid_upper'],True)
 for a,b in [(1,127),(1,16383),(1,1),(127,1)]:
  m=attr(M,gate=(a,b));cp=m.wire();fee=len(cp)-len(B);g=F(b,a+b);u=U-8*(fee-fee0)
  for r in R:
   h=F(r['gate'][1],sum(r['gate']));c=max(g/h,(1-g)/(1-h),F(1));u=min(u,F(r['paid_exact'][1])+8*(r['bytes']-len(cp))+N*logb(c)[1])
  if best and u<=F(best['paid_exact'][0]):continue
  if perf_counter()>=end:break
  q=P.score(ns,a,b,fee,end-perf_counter());iv=logR(q['relative_paid']);r=dict(arm='pair_stream',id=0,gate=[a,b],bytes=len(cp),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),raw_gain_before_fee=list(map(float,[x+8*fee for x in iv])),seconds=q['seconds'],sha=H(cp),module=type(m).__module__,class_name=type(m).__name__,path='clutrr_phase72_pair_stream_rawselected.bin');R.append(r);print(r,flush=True)
  if best is None or iv[0]>F(best['paid_exact'][1]):best=r;Path(r['path']).write_bytes(cp)
 P.close();O=dict(scope='source exact streamed two-key controller, actual same baseline, no test',best=best,rows=R,seconds=perf_counter()-t);Path('clutrr_phase72_pair_stream_score_result.json').write_text(json.dumps(O,indent=2));print('complete',best['paid_gain'],O['seconds'],flush=True)
