"""Actual authorized structured TRAIN source-only stopped span target mass.
Existing verified JML1 local byte/STOP ledgers, no raw observer replay,
JQG2 query/answer unchanged. Input/query bytes read only to align source
records; no train answers, independent evaluation or new fitting.
"""
import json,base64,hashlib,struct,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from phase244_latent_key_geometry import load
from jml_symbol_mass import symbol_masses
from causal_completed_span import Provider,STOP
from role_capture_prefix import endpoint
from phase330_completed_span_panel import mul,dy
from predictive_state_operations import ticks

def main(sec,out):
    t=time.monotonic();base,bank,G,D,w,pp,g,_=load();m=json.loads(Path('prontoqa_train_metadata.json').read_text());raw=Path('prontoqa_train_inputs.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['input_sha256'];X=tuple(tuple(base64.b64decode(q[k],validate=True)for k in ('source','query'))for q in map(json.loads,raw.splitlines()));pbi=Path('phase170_ppm_byte.private.bin').read_bytes();rli=Path('phase192_structured_local_ratio.private.bin').read_bytes();P=Provider(G,2);R=[];bits=[0,0];S=1<<24;events=spans=0
    for (i,j,A),ab in zip(symbol_masses(X,pp,F(*g),pbi,rli,trusted=True,select=(0,)),X,strict=True):
        if time.monotonic()-t>sec:raise TimeoutError('actual complete owner source ledger deadline')
        assert j==0 and len(A)==len(ab[0])+1 and P.phase==0;a=b=1;c=d=0
        for y,(lo,hi) in zip((*ab[0],STOP),A,strict=True):
            ml,el=endpoint(lo,False);mh,eh=endpoint(hi,True);a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True);z=P.push(y);events+=1
            if z is not None:
                lo,hi=dy(a,c),min(F(1),dy(b,d));assert 0<lo<=hi<=1;ml,el=endpoint(lo,False);mh,eh=endpoint(hi,True);R.append((ml,el,mh,eh));bits[0]+=ticks(1/hi,24)[0];bits[1]+=ticks(1/lo,24)[1];spans+=1;a=b=1;c=d=0
        for y in (*ab[1],STOP):P.push(y)
    assert P.fields==2*len(X)and not P.buf;B=Path(out+'.private.bin');B.write_bytes(b''.join(struct.pack('<QqQq',*r)for r in R));Q=dict(scope='actual complete authorized structured TRAIN source-only first-delimiter/STOP JML target mass, existing owner positive byte ledger reused; query/answer old unchanged, no new raw replay',source_token=m['input_sha256'],old_jqg_sha256=hashlib.sha256(base).hexdigest(),pbi_sha256=hashlib.sha256(pbi).hexdigest(),rli_sha256=hashlib.sha256(rli).hexdigest(),mass_sha256=hashlib.sha256(B.read_bytes()).hexdigest(),frames=len(X),events=events,spans=spans,old_source_nll_bits=[a/S for a in bits],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(Q,indent=2));return Q
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
