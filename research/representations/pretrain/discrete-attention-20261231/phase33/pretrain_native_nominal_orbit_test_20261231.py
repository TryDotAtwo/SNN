from fractions import Fraction as F
from itertools import product
from time import perf_counter
import json
from nominal import *

# Opaque variable byte strings with overlaps, two sorts, two fixed anchors.
# First-step fresh allocation, shared aliases, finite reallocation after dropping
# some old names; repeated rows across many concrete states. No semantic labels.
def rows(q,r,typ,w=F(1,2)):
    if q==0:
        return (Action(w,1,(2,3),(2,b':'),(0,0)),Action(1-w,1,(2,3),(3,b':'),(0,1)))
    if q==1:
        assert r==(2,3)
        return (Action(F(1,3),2,(3,4),(3,4),(1,)),
                Action(F(1,3),2,(2,4),(2,4,2),(1,)),
                Action(F(1,3),2,(3,3),(2,b';',3)))
    if q==2:
        a,b=r
        return (Action(F(1,4),None,(),(a,b'/',b),(),True),
                Action(F(1,4),None,(),(1,b'/',a),(),True),
                Action(F(1,2),None,(),(2,),(),True))
    raise AssertionError(q)

def independent():
    atoms=(b'A',b'Z',b'a',b'ab',b'aba',b'x',b'xy',b'b',b'ba',b'z',b'zy')
    typ=(0,1,0,0,0,0,0,1,1,1,1)
    checks=0;post=0;caps=0;colors=0
    for pref,L in [(True,0),(True,1),(True,2),(True,3),(True,4),(False,1),(False,2),(False,3),(False,4)]:
        # Predeclared representative prefixes with overlapping spelling.
        for w in (b'',b'a',b'ab',b'a:',b'ab:',b'x:',b'z:',b'Z',b'ba:',b'a:a',b'ab:x',b'a:ab',b'a:a/'):
            if len(w)!=L:continue
            d=byte_observer(w,pref)
            C=Colored(atoms,typ,(0,1),d,rows);D=Direct(atoms,typ,(0,1),d,rows)
            c=C.run(0,(None,None),3)
            d0=D.run(0,(None,None),3)
            assert [c[k] for k in ('accept','reject','live')]==[d0[k] for k in ('accept','reject','live')],(pref,w,c,d0)
            checks+=1;colors+=len(C.colors)
            b=C.run(0,(None,None),3,cap=2)
            assert b['lo']<=c['accept']<=b['hi'];caps+=1
            if c['accept']:
                e=C.run(0,(None,None),3,expected=True);counts=e['counts'];k=(0,(-1,-1),())
                assert counts[k,0]+counts[k,1]==1
                C1=Colored(atoms,typ,(0,1),d,lambda q,r,t:rows(q,r,t,F(3,4)))
                rr=C1.run(0,(None,None),3)
                assert rr['accept']/c['accept']==(F(3,2)*counts[k,0]+F(1,2)*counts[k,1])
                # exactly one terminal row occurrence conditional success
                assert sum(v for ((q,_,_),j),v in counts.items() if q==2)==1
                post+=1
    # Exact stopped whole law normalization for ambiguous raw prefix and
    # lexical symbols not prefix-free is already captured by raw byte DFA.
    print(json.dumps({'controls':checks,'cap_controls':caps,'posterior_edit_controls':post,'mean_colors':colors/checks}))

def benchmark():
    # More opaque spellings; observer is short and does not distinguish most.
    atoms=(b'A',b'Z')+tuple(('a%02d'%j).encode() for j in range(16))+tuple(('z%02d'%j).encode() for j in range(16))
    typ=(0,1)+(0,)*16+(1,)*16;d=byte_observer(b'a00:',True)
    t=perf_counter();C=Colored(atoms,typ,(0,1),d,rows);prep=perf_counter()-t;t=perf_counter();c=C.run(0,(None,None),3);tc=perf_counter()-t
    t=perf_counter();D=Direct(atoms,typ,(0,1),d,rows);prepD=perf_counter()-t;t=perf_counter();r=D.run(0,(None,None),3);td=perf_counter()-t
    for k in ('accept','reject','live'):assert c[k]==r[k]
    print(json.dumps({'benchmark':{'atoms':len(atoms),'colors':len(C.colors),'quotient':{'prep_s':prep,'run_s':tc,**{k:v for k,v in c.items() if isinstance(v,int)}},'direct':{'prep_s':prepD,'run_s':td,**{k:v for k,v in r.items() if isinstance(v,int)}},'accept':str(c['accept'])}}))
if __name__=='__main__':independent();benchmark()
