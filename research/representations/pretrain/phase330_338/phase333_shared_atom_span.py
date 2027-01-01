"""Actual prior-field old atom registry as a normalized stopped span expert.
No new stored lexical table. We use only actual old admitted capture counts,
with actual old delimiter weights, conditioned on valid first-cut renderings.
Complete source-only chart; no heldout or old PPM observer replay.
"""
import json,hashlib,resource,struct,time,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from causal_completed_span import Provider,STOP
from global_ppm_suffix import Model
from phase194_joint_local import read_jml
from role_capture_ppm import captures
from phase315_content_source import read
from phase330_completed_span_panel import mul,dy
from predictive_state_operations import ticks

def valid_cut(D,w,delimiter):
    # For candidate w + chosen actual delimiter (or w + STOP), no
    # completed earlier raw delimiter, and requested final cut wins
    # owner's longest/first ordering if several end together.
    if delimiter:
        q=dict(D)[delimiter];x=w+q;end=len(x)
    else:x=w;end=len(x)+1
    cuts=[(p+len(v),-len(v),i)for i,v in D if (p:=x.find(v))>=0]
    if not cuts:return delimiter==0
    t,_,i=min(cuts);return t==end and i==delimiter

def main(sec,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);I=read(J['columns']['inverse']);o=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(o).hexdigest()==J['binding']['old_sha256'];M=Model.read(o);A=read_jml(M.jml)[2];P=Provider(A.G,2);tot=[[0]*(1+len(D))for D in P.D];cache={};rows=[];field=bytearray();spans=0;stops=0;a=b=1;c=d=0;hits=active=positive=upper=0
    for j,((y,),(ml,el,mh,eh))in enumerate(zip(struct.iter_unpack('<H',Y),struct.iter_unpack('<QqQq',I),strict=True)):
        if j%1024==0 and time.monotonic()-t>sec:raise TimeoutError('actual owner capture source deadline')
        a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True)
        if y!=STOP:field.append(y)
        z=P.push(y)
        if z is None:continue
        p=z.phase;w=z.body;k=z.delimiter;weights=A.rows[p][1];n=sum(v*e for v,e in zip(tot[p],weights));h=A.global_atoms.get(w,0)*weights[k] if valid_cut(P.D[p],w,k)else 0;assert 0<=h<=n;rows.append((h,n,a,c,b,d));spans+=1;a=b=1;c=d=0
        if n:active+=1
        if h:
            hits+=1;q=F(h,n)*dy(rows[-1][4],rows[-1][5]);
            if q>1:positive+=1;upper+=ticks(q,24)[1]
        if y==STOP:
            f=bytes(field);field.clear();C=tuple(captures(A.G,f,p));before={v:A.global_atoms.get(v,0)for _,_,v,_,_ in C};A.update(f,p,C);stops+=1
            for v,n0 in before.items():
                delta=A.global_atoms.get(v,0)-n0
                if not delta:continue
                if v not in cache:cache[v]=tuple(tuple(valid_cut(D,v,k)for k in range(len(D)+1))for D in P.D)
                for p0,V in enumerate(cache[v]):
                    for k0,ok in enumerate(V):tot[p0][k0]+=delta*ok
    assert j+1==J['events'] and stops==J['binding']['fields'] and not P.buf and len(rows)==spans
    # Independent final exact counts, no stored extra cache required.
    assert tot==[[sum(n for w,n in A.global_atoms.items()if valid_cut(D,w,k))for k in range(len(D)+1)]for D in P.D]
    X=Path(out+'.private.bin');X.write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in rows));B=dict(scope='actual same source stopped span law reusing only admitted old prior-field atom/old delimiter counts; actual valid-render conditioning, no new mutable learned storage, no fitted gate yet',events=J['events'],spans=spans,stops=stops,active=active,hits=hits,positive=positive,free_per_span_upper_bits=upper/(1<<24),old_distinct_atoms=len(A.global_atoms),phase_cut_total_tickets=tot,same_final_exact_count=True,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
