"""Preregistered independent AQuA-RAT raw teacher transfer; frozen CPs."""
import sys,math,json,time,hashlib,struct,subprocess
from pathlib import Path
from fractions import Fraction as F
import joint_native as J
from jqp_joint_memory import APQ,Outer,Ratio,pack
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class CountOffers(J.Offers):
 def __init__(self,p,root):super().__init__(p,root);self.sites=0;self.offers=0
 def exact_starts(self,prefix):
  r,a=super().exact_starts(prefix)
  if a:self.sites+=1;self.offers+=len(a)
  return r,a
def main(tmp,root,mod):
 st=time.perf_counter();cp=(tmp/'joint.bin').read_bytes();base,p=J.unpack(cp);module=Path(mod).read_bytes()
 jqe=pack(base,p,module,0);jqr=pack(base,p,module,1);oldr=pack(base,p,b'',1)
 assert jqe==Path('JQP1_exact_outer.bin').read_bytes() and jqr==Path('JQP1_rounded_outer.bin').read_bytes()
 rawsource=Path('aqua_jqp_source.jsonl');seal=Path('aqua_jqp_frozen.json')
 assert not rawsource.exists() and not seal.exists()
 with seal.open('x')as f:json.dump(dict(source='https://raw.githubusercontent.com/google-deepmind/AQuA/master/test.json',models={str(z):sha(z)for z in [tmp/'joint.bin',tmp/'base.bin',Path(mod),Path('JQP1_rounded_outer.bin'),Path('JQP1_exact_outer.bin')]},old_rounded_wrapper_sha=hashlib.sha256(oldr).hexdigest(),assets={z:sha(z)for z in ['jqp_joint_memory.py','jqp_deploy.py',__file__]},scope='entire official untokenized test; no new fitting'),f,indent=2)
 subprocess.run(['curl','-fLsS','--max-time','90','https://raw.githubusercontent.com/google-deepmind/AQuA/master/test.json','-o',str(rawsource)],check=True)
 D=[];N=0
 for l in rawsource.read_bytes().splitlines():
  if not l.strip():continue
  x=json.loads(l);assert all(isinstance(x[k],str)for k in ['question','rationale','correct'])and isinstance(x['options'],list)and all(isinstance(a,str)for a in x['options'])
  d='\n'.join([x['question'],*x['options'],x['rationale'],x['correct']]).encode();D.append(d)
 assert D and all(D)
 Path('aqua_jqp_source_manifest.json').write_text(json.dumps(dict(source_sha256=sha(rawsource),source_bytes=rawsource.stat().st_size,documents=len(D),body_bytes=sum(map(len,D)),doc_sha256=J.docsha(D),serialization='question LF options one per LF rationale LF correct; no marker injection'),indent=2))
 decoder=APQ(base,module);P=CountOffers(p,root);outer=Outer(P);strong=J.Base((tmp/'base.bin').read_bytes())
 wires=[len(cp),len(oldr),len(jqe),len(jqr),8+len(base)+len(module),(tmp/'base.bin').stat().st_size]
 R=[Ratio()for _ in range(4)];B=[0.]*6;maxK=0;rounds=[0]*4;fallback=[0]*4;reg=[0.]*4;max_inner=max_ppm=max_counts=0;active=0
 for t,d in enumerate(D):
  decoder.reset();outer.reset();ss=strong.raw(d);assert len(ss)==len(d)
  for y,snum in zip(d,ss):
   pa,pb=decoder.observe(y);v=outer.step(y,pb,pa);ps=v+[pa,F(snum,1<<64)]
   active+=int(v[2]!=pa)
   for i,z in enumerate(ps):B[i]+=math.log2(z.denominator)-math.log2(z.numerator)
   R[0].add(v[2],pa);R[1].add(v[3],pa);R[2].add(v[3],v[1]);R[3].add(v[3],ps[5]);N+=1
  maxK=max(maxK,outer.maxK);max_inner=max(max_inner,sum(len(x)for x in decoder.W.values()));max_ppm=max(max_ppm,sum(len(p.r)*12 for p in decoder.P.values()));max_counts=max(max_counts,sum(len(v)for v in decoder.C.values()))
  for i in range(4):rounds[i]+=outer.rounds[i];fallback[i]+=outer.fallback[i];reg[i]+=outer.regret[i]
  if t%100==99:print(json.dumps(dict(progress=t+1,bytes=N,wall=time.perf_counter()-st)),flush=True)
 result=dict(scope='entire AQuA-RAT official untokenized test; frozen raw teacher likelihood; not Q-only',docs=len(D),bytes=N,names=['JCG exact','JCG rounded additive','JQP exact outer','JQP rounded additive','APQ standalone','strong raw CGM'],bits=B,bpb=[x/N for x in B],wire_bytes=wires,complete_bits=[x+8*w for x,w in zip(B,wires)],native_launch_sites=P.sites,native_offers=P.offers,native_changed_probability_events=active,outer_max_support=maxK,outer_rounds=rounds,outer_fallbacks=fallback,outer_regret_display_bits=reg,inner_peak_touched_ticket_bytes=max_inner,inner_full_ticket_bytes=decoder.K*len(decoder.E),ppm_peak_used_bytes=max_ppm,ppm_cap_bytes=sum(p.cap*12 for p in decoder.P.values()),inner_peak_sparse_count_entries=max_counts,precertificate_sec=time.perf_counter()-st)
 result['exact_paid']={name:r.finish(w)for name,r,w in zip(['JQPexact_vs_APQ','JQProunded_vs_APQ','JQProunded_vs_JCGrounded','JQProunded_vs_strong_raw'],R,[wires[4]-wires[2],wires[4]-wires[3],wires[1]-wires[3],wires[5]-wires[3]])};result['complete_sec']=time.perf_counter()-st
 Path('aqua_jqp_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
