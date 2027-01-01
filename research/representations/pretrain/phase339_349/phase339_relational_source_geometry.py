"""Causal typed occurrence-link source geometry, exact direct matched controls.
No current target parse or answer used to choose witnesses. Prior completed
argument tuple is the root; stored links connect consecutive observed typed
argument tuples inside the actual pair reset. Rendering via existing old
physical templates/delimiter counts, all compatible paths marginalized.
This is an observed transition *control*, not latent reasoning evidence.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,struct,time,sys,resource
from global_ppm_suffix import Model
from phase194_joint_local import read_jml
from phase315_content_source import read
from causal_completed_span import Provider,STOP
from phase330_completed_span_panel import mul,dy
from phase333_shared_atom_span import valid_cut
from role_capture_prefix import endpoint
from predictive_state_operations import ticks

def binding(G,e):
    T=G.templates[e.template];ns=tuple(T.namespaces);return (ns,e.arguments) if ns else None

def render(A,p,D,counts,w,k):
    # Shared output renderer for linked and root-detached candidate bank.
    # General arbitrary finite argument arity; role type tuple equality
    # and actual norm, not learned raw labels or arbitrary nearest matches.
    if not counts:return None
    T,K=A.rows[p];den=hit=0
    for (ns,values),n in counts.items():
        for i,t in enumerate(A.G.templates):
            if tuple(t.namespaces)!=ns:continue
            body=t.anchors[0]+b''.join(v+a for v,a in zip(values,t.anchors[1:]));q=n*T[i]
            for d,z in enumerate(K):
                if valid_cut(D,body,d):
                    den+=q*z
                    if d==k and body==w:hit+=q*z
    return F(hit,den)if den else None

def main(sec,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);I=read(J['columns']['inverse']);O=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(O).hexdigest()==J['binding']['old_sha256'];A=read_jml(Model.read(O).jml)[2];P=Provider(A.G,2);V=tuple(struct.iter_unpack('<QQQqQq',Path('phase336_shared_template_span.private.bin').read_bytes()));rate=F(1853,8192);rows=[[],[]];G=defaultdict(Counter);C=Counter();last=None;field=bytearray();a=b=1;c=d=0;spans=stops=links=repeated=0;peak=0;H=[Counter(),Counter()];U=[0,0];R=F(1)
    for j,((y,),(ml,el,mh,eh))in enumerate(zip(struct.iter_unpack('<H',Y),struct.iter_unpack('<QqQq',I),strict=True)):
        if j%1024==0 and time.monotonic()-t>sec:raise TimeoutError('actual complete source time cap')
        a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True)
        if y!=STOP:field.append(y)
        z=P.push(y)
        if z is None:continue
        # Prior immutable STM span ratio chart; same old reserve and raw
        # causal source. New candidate score relative to strongest STM.
        h,n,ml,el,mh,eh=V[spans];lo=1-rate+rate*F(h,n)*dy(ml,el) if n else F(1);hi=1-rate+rate*F(h,n)*dy(mh,eh) if n else F(1);oldlo,oldhi=dy(a,c),dy(b,d)
        B=(G.get(last),C) if last is not None else (None,None)
        for i,B0 in enumerate(B):
            q=render(A,z.phase,P.D[z.phase],B0,z.body,z.delimiter)if B0 else None;active=q is not None;hit=bool(q);H[i]['active']+=active;H[i]['hit']+=hit
            if q:
                x=q*oldlo/hi;w=q*oldhi/lo;al,el=endpoint(x,False);ah,eh=endpoint(w,True)
                if w>1:H[i]['positive']+=1;U[i]+=ticks(w,24)[1]
            else:al=ah=1;el=eh=0
            rows[i].append((int(hit),int(active),al,el,ah,eh))
        key=binding(A.G,z)
        if key is not None:
            if last is not None:
                links+=1;repeated+=bool(G[last].get(key));G[last][key]+=1;C[key]+=1
            last=key;peak=max(peak,sum(len(x)for x in G.values()))
        if y==STOP:A.update(bytes(field),z.phase);field.clear();stops+=1
        if z.reset:G.clear();C.clear();last=None
        spans+=1;a=b=1;c=d=0
    assert spans==len(V) and j+1==J['events'] and stops==J['binding']['fields'] and not P.buf
    for i,R in enumerate(rows):Path(out+f'.{i}.private.bin').write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in R))
    B=dict(scope='complete same natural TRAIN causal typed observed-link vs same-provider root-detached control, actual proper template render; free independent gate upper only, not learned relation model or reasoning',events=J['events'],spans=spans,stops=stops,observed_links=links,repeated_links=repeated,peak_pair_unique_links=peak,rows=[dict(H[i],free_per_span_upper_bits=U[i]/(1<<24))for i in range(2)],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
