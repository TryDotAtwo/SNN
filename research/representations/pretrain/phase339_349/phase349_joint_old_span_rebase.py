"""Complete actual aligned target-only stopped-span old mass for LDJ1.
Uses verified STM and direct joint linked/detached source charts; no new
old observer or fitting, no independent evaluation data.
"""
import hashlib,json,struct,time,sys,resource
from fractions import Fraction as F
from pathlib import Path
from phase315_content_source import read
from causal_completed_span import Provider
from global_ppm_suffix import Model as RSG
from phase194_joint_local import read_jml
from local_donor_joint_reader import Model
from shared_template_span_reader import Model as STM
from phase330_completed_span_panel import mul,dy
from role_capture_prefix import endpoint
from predictive_state_operations import ticks

def chart(path):return tuple((F(h,n)*dy(a,b),F(h,n)*dy(c,d))if n else(F(1),F(1))for h,n,a,b,c,d in struct.iter_unpack('<QQQqQq',Path(path).read_bytes()))
def main(sec,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);I=read(J['columns']['inverse']);old=Path('phase346_joint_donor_portable.initial.private.bin').read_bytes();M=Model.read(old);B=STM.read(M.old);assert hashlib.sha256(B.old).hexdigest()==J['binding']['old_sha256'];A=read_jml(RSG.read(B.old).jml)[2];P=Provider(A.G,2);R=(chart('phase336_shared_template_span.private.bin'),chart('phase339_relational_source_geometry.0.private.bin'),chart('phase339_relational_source_geometry.1.private.bin'));assert all(len(q)==len(R[0])for q in R);rows=[];a=b=1;c=d=0;raw=[0,0];n=0
    for j,((y,),(ml,el,mh,eh))in enumerate(zip(struct.iter_unpack('<H',Y),struct.iter_unpack('<QqQq',I),strict=True)):
        if j%1024==0 and time.monotonic()-t>sec:raise TimeoutError('actual complete old target source deadline')
        a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True);z=P.push(y)
        if z is None:continue
        s0,s1=R[0][n];x0=1-B.rate+B.rate*s0;x1=1-B.rate+B.rate*s1;v0=1-sum(M.rates)+sum(w*R[i+1][n][0]for i,w in enumerate(M.rates));v1=1-sum(M.rates)+sum(w*R[i+1][n][1]for i,w in enumerate(M.rates));u=x0*v0;v=x1*v1;raw[0]+=ticks(u,24)[0];raw[1]+=ticks(v,24)[1];lo=u/dy(b,d);hi=min(F(1),v/dy(a,c));assert 0<lo<=hi<=1;ml,el=endpoint(lo,False);mh,eh=endpoint(hi,True);rows.append((ml,el,mh,eh));n+=1;a=b=1;c=d=0
    assert n==len(R[0]) and not P.buf;X=Path(out+'.private.bin');X.write_bytes(b''.join(struct.pack('<QqQq',*r)for r in rows));H=dict(scope='actual complete same raw source stopped-span LDJ1 old mass from previously owner verified controls; no new raw replay, no fitting',source_token=J['binding']['source_jsonl_sha256'],old_cp_sha256=hashlib.sha256(old).hexdigest(),old_rsg_sha256=J['binding']['old_sha256'],spans=n,events=J['events'],chart_sha256=hashlib.sha256(X.read_bytes()).hexdigest(),raw_over_rsg_bits=[v/(1<<24)for v in raw],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(H,indent=2));return H
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
