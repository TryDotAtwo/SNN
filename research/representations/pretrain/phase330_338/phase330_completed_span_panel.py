"""Actual same natural TRAIN completed-span source chart and lexical controls.
One read of the verified RSG1 target ledger; no raw old replay, no heldout.
Complete words and source chart private; aggregate only public.
"""
import hashlib,json,resource,struct,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from causal_completed_span import Provider,STOP
from latent_stack_keyed import Model
from predictive_state_operations import ticks
from phase315_content_source import read

def mul(m,e,a,b,up):
    z=m*a;j=max(0,z.bit_length()-64);q=z>>j
    if up and (q<<j)<z:q+=1
    if q.bit_length()>64:
        assert q==1<<64;q>>=1;j+=1
    return q,e+b+j

def dy(m,e):return F(m<<e)if e>=0 else F(m,1<<-e)

def main(seconds,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);I=read(J['columns']['inverse']);M=Model.read(Path('phase306_natural_key_geometry.0.cp.private.bin').read_bytes());P=Provider(M.G,M.reset);pairs=[defaultdict(Counter)for _ in range(2)];total=[Counter(),Counter()];rows=[[],[]];E=J['events'];assert len(Y)==2*E and len(I)==32*E
    H=Counter();arity=Counter();roles=Counter();words=Counter();fs=bytes();a=b=1;c=d=0;count=0;stops=0;lengths=Counter();maxlen=0;first=0
    for j,((y,),(ml,el,mh,eh)) in enumerate(zip(struct.iter_unpack('<H',Y),struct.iter_unpack('<QqQq',I),strict=True)):
        if j%1024==0 and time.monotonic()-t>seconds:raise TimeoutError('explicit actual source preparation deadline')
        a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True);z=P.push(y)
        if z is None:continue
        # Rendering parity against the *current known* exact contiguous
        # original source bytes and STOP. No future content for context.
        actual=struct.unpack_from('<'+'H'*(j+1-first),Y,2*first);assert P.render(z)==actual
        assert len(actual)==len(z.body)+(1 if z.final else len(dict(P.D[z.phase])[z.delimiter]));word=z.word;keys=((z.phase,),(z.phase,z.previous));l=j+1-first;maxlen=max(maxlen,l);lengths[l]+=1;first=j+1
        lo,hi=dy(a,c),dy(b,d);assert 1<=lo<=hi
        for k,tab,T,R in zip(keys,pairs,total,rows):
            n=T[k];h=tab[k][word];R.append((h,n,a,c,b,d));tab[k][word]+=1;T[k]+=1
        H[z.phase,z.delimiter]+=1;arity[len(z.arguments)]+=1;roles[z.phase,z.template]+=1;words[z.phase,word]+=1;count+=1;stops+=z.final;a=b=1;c=d=0
    assert count==sum(H.values()) and first==E and stops==J['binding']['fields'] and len(P.buf)==0
    A=[];S=1<<24
    for i,R in enumerate(rows):
        h0=n0=upper=0;positive=0;active=sum(n>0 for h,n,*_ in R)
        for h,n,ml,el,mh,eh in R:
            h0+=h>0
            if h:
                q=F(h,n)*dy(mh,eh)
                if q>1:positive+=1;upper+=ticks(q,24)[1]
        # Source private sufficient chart; fixed contextual law's free
        # gate per-occurrence relaxed upper ignores all miss penalties.
        X=Path(out+f'.{i}.private.bin');X.write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in R));A.append(dict(rows=len(R),active=active,hits=h0,positive=positive,free_per_event_upper_bits=upper/S,contexts=len(total[i]),distinct_words=sum(len(z)for z in pairs[i].values())))
    B=dict(scope='actual same complete causal first-delimiter/STOP span raw geometry, exact rendering and lexical reuse upper; not learned rates, not physical CP or generalization',events=E,spans=count,stops=stops,span_phase_delimiter_counts=[(p,d,n)for(p,d),n in sorted(H.items())],distinct_phase_words=len(words),role_classes=len(roles),argument_arity_counts=sorted(arity.items()),max_span_events=maxlen,lexical=A,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__': print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
