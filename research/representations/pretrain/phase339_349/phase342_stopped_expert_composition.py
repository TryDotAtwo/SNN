"""Exact same-source whole-span gate between verified deterministic LCP
and STM stopped template law, shared RSG reserve. Existing color/target
ledger only, no raw observer replay or new model family variants.
"""
from fractions import Fraction as F
from pathlib import Path
import json,hashlib,struct,sys,time,resource
from phase315_content_source import read
from latent_stack_content import Model
from role_capture_prefix import endpoint
from phase330_completed_span_panel import mul,dy
from causal_completed_span import Provider
from predictive_state_operations import ticks

def main(sec,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);I=read(J['columns']['inverse']);Z=Path('phase325_affine_joint_fit.proposal.private.bin').read_bytes();M=Model.read(Z);assert hashlib.sha256(M.old).hexdigest()==J['binding']['old_sha256'];C=Path('phase326_affine_runtime.colors.private.bin').read_bytes();assert len(C)==4*J['events'];P=Provider(M.G,M.reset);E=tuple((F(r.reserve,r.total),{y:F(n,r.total)for y,n in r.extra})for typ,h in zip(M.types,M.heads)for i in range(typ.dim)for r in (dict(h.rows).get(i,h.default),));V=tuple(struct.iter_unpack('<QQQqQq',Path('phase336_shared_template_span.private.bin').read_bytes()));lam=F(1853,8192);a=b=1;c=d=0;rows=[];basis=[0,0];maxlen=0;spans=0;S=1<<24
    for j,((y,),(ml,el,mh,eh),(k,))in enumerate(zip(struct.iter_unpack('<H',Y),struct.iter_unpack('<QqQq',I),struct.iter_unpack('<I',C),strict=True)):
        if j%1024==0 and time.monotonic()-t>sec:raise TimeoutError('actual packet deadline')
        r,D=E[k];n=D.get(y,F(0));lo=r+n*dy(ml,el);hi=r+n*dy(mh,eh);x,p=endpoint(lo,False);z,q=endpoint(hi,True);a,c=mul(a,c,x,p,False);b,d=mul(b,d,z,q,True)
        z=P.push(y)
        if z is None:continue
        h,N,ml,el,mh,eh=V[spans];sl=1-lam+lam*F(h,N)*dy(ml,el)if N else F(1);sh=1-lam+lam*F(h,N)*dy(mh,eh)if N else F(1);lo,hi=dy(a,c),dy(b,d);basis[0]+=ticks(lo,24)[0];basis[1]+=ticks(hi,24)[1];ml,el=endpoint(lo/sh,False);mh,eh=endpoint(hi/sl,True);rows.append((1,1,ml,el,mh,eh));spans+=1;a=b=1;c=d=0
    assert spans==len(V) and not P.buf;Path(out+'.private.bin').write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in rows));B=dict(scope='same complete source deterministic stopped LCP/STM composition, existing decoded colors and target ratios only; raw chart not fitted',events=J['events'],spans=spans,lcp_raw_bits=[x/S for x in basis],lcp_initial_bytes=len(Z),rsg_initial_bytes=len(M.old),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
