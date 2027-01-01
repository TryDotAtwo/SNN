"""Project the entire accepted RBC2 raw donor measure into actual
ordered-binding scan. Each direct conditional row retains its own full
all-field normalizer and exact independent fallback. New relation weights
the SAME direct raw path law, not a weaker original donor. Source-only.
"""
from pathlib import Path
from phase455_shared_latent_span import fields,weight_boxes,Hazard,Overlay,Reader,F
from phase461_joint_boundary_panel import ports,fl,ce
import pickle,json,time,resource
from collections import Counter
def main():
 t=time.monotonic();I=fields();S,P=pickle.loads(Path('phase468_ordered_anchor_packet.private.bin').read_bytes())
 raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=raw.pop(0);assert S==1<<H['bits']
 hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));assert hz.depth<=1 and hz.rate(b'')==0
 M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes())
 q=Reader(Path('phase467_joint_boundary_bank.cp.private.bin').read_bytes());assert q.raw(4)==b'RBC2';bank=[(q.uint(),q.uint(),q.uint())for _ in range(q.uint())];T=sum(w for a,b,w in bank)
 C=Counter();out=[]
 for i,(f,row,old) in enumerate(zip(I,raw,P,strict=True)):
  prior=f[:-1];w=f[-1];rp,L,U=weight_boxes(prior,row['anchors'],M,S);idx={p:j for j,p in enumerate(rp)}
  components=[];neutral=F(0);rlo=rhi=F(0);surv=hz.survival(w);rate=hz.rate(w)
  for a,b,ticket in bank:
   wg=F(ticket,T)
   if a==b==0:neutral+=wg;continue
   zl=zh=0;hitl=hith=F(0)
   for k,s in enumerate(prior):
    oldl=oldh=0
    for j in range(len(s)+1):
     z=idx[k,j];al=L[z] if a in ports(s,j)else 0;ah=U[z]if a in ports(s,j)else 0
     if j==len(s):el=oldl+al;eh=oldh+ah
     else:
      v=hz.rate(s[j-1:j])if j else hz.default;p0,p1=v.numerator,v.denominator
      el=oldl*p0//p1;eh=(oldh*p0+p1-1)//p1
      oldl=oldl*(p1-p0)//p1+al;oldh=(oldh*(p1-p0)+p1-1)//p1+ah
     if b in ports(s,j):zl+=el;zh+=eh
   if not zh:neutral+=wg;C['fallback_rows']+=1;continue
   assert zl>0
   for k,j in row['hits']:
    e=j+len(w);s=prior[k]
    if a in ports(s,j)and b in ports(s,e):
     v=surv*(1 if e==len(s)else rate);hitl+=F(L[idx[k,j]],S)*v;hith+=F(U[idx[k,j]],S)*v
   lo=wg*S/zh;hi=wg*S/zl
   rlo+=lo*hitl;rhi+=hi*hith
   context=prior[0];starts=tuple((l,h)if a in ports(context,j)else(0,0)for j,(l,h)in enumerate(old['starts']))
   end=tuple(int(b in ports(context,j))for j in range(len(context)+1));hits=tuple((s,e,l,h)for s,e,l,h in old['hits']if a in ports(context,s)and end[e])
   components.append(dict(coefficient=(lo,hi),starts=starts,end_weights=end,hits=hits))
  if neutral:
   rlo+=neutral*old['raw'][0];rhi+=neutral*old['raw'][1]
   components.insert(0,dict(coefficient=(neutral,neutral),starts=old['starts'],end_weights=(1,)*(old['length']+1),hits=old['hits']))
  B0,B1=old['direct'];f0,f1=old['fixed'];wa=old['raw_weight'];assert max(B0,f0+wa*rlo)<=min(B1,f1+wa*rhi)
  out.append(dict(length=old['length'],events=old['events'],anchors=old['anchors'],hazards=old['hazards'],components=tuple(components),fixed=old['fixed'],direct=old['direct'],raw=(rlo,rhi),raw_weight=wa))
  C['frames']+=1;C['components']+=len(components);C['context_positions']+=len(old['starts'])
 Path('phase472_matched_bank_packet.private.bin').write_bytes(pickle.dumps((S,out)))
 O=dict(scope='complete actual RBC2 raw path measure, all-field per-conditional-row original normalizers and exact independent fallback; context projection only for ordered relation weights, target raw hits actual, no heldout',counts=dict(C),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase472_matched_bank_packet.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
