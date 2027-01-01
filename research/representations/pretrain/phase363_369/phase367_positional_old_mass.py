"""Actual same complete natural source LDP1 old stopped mass rebase.
Use existing exact positive source coefficients and selected physical rate,
no raw/old replay. Direct signed mass update with common old B endpoints.
"""
import json,pickle,hashlib,struct,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from positional_donor_model import Model
from local_donor_joint_reader import Model as LDJ
from role_capture_prefix import endpoint
from predictive_state_operations import ticks

def main(out):
    t=time.monotonic();oldhash,source,rates,guard,R=pickle.loads(Path('phase365_positional_source_chart.private.bin').read_bytes());z=Path('phase365_positional_source_chart.proposal.private.bin').read_bytes();M=Model.read(z);assert hashlib.sha256(M.old).hexdigest()==oldhash and tuple(guard)==(M.guard.op,M.guard.age) and tuple(rates)==LDJ.read(M.old).rates;x=M.rate;V=[];raw=[0,0];S=1<<24
    for B,Q in R:
        d=F(0)
        for a,w in zip(rates,Q):
            if w is None:continue
            H,N,p,_=w;d+=a*(((1-x)*H[0]+x*H[1])/((1-x)*N[0]+x*N[1])-p)
        lo=B[0]+d;hi=min(F(1),B[1]+d);assert 0<lo<=hi<=1;v=1+d/(B[1]if d>0 else B[0]);q=1+d/(B[0]if d>0 else B[1]);raw[0]+=ticks(v,24)[0];raw[1]+=ticks(q,24)[1];ml,el=endpoint(lo,False);mh,eh=endpoint(hi,True);V.append((ml,el,mh,eh))
    P=Path(out+'.private.bin');P.write_bytes(b''.join(struct.pack('<QqQq',*r)for r in V));B=dict(scope='actual complete source stopped LDP1 old mass from exact same Phase365 signed donor coefficient chart; no new fitting or raw replay',events=len(R),source_token=source,old_ldj_sha256=oldhash,old_ldp_sha256=hashlib.sha256(z).hexdigest(),mass_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),raw_gain_over_ldj_bits=[v/S for v in raw],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(sys.argv[1]),indent=2))
