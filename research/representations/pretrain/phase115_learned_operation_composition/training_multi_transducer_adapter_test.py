"""Actual ABI integration on manufactured in-memory raw only."""
from fractions import Fraction as F
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
from phase102_causal_provider import provider_wire
from phase109_direct_provider import direct_wire
from phase112_multitransducer import NativeMulti,Term,tmg_wire,tmg_read,mapwire,fields,put
from multi_transducer_select_v2 import *
from training_multi_transducer_fit_v2 import pair,mask4

def test():
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1))
    inc=direct_wire(provider_wire(base,3,{0:2}),1,5)
    # Fixed manufactured bytes; no actual corpus. Repetition only exercises
    # source wrapper, explicit groups, positive source summary and term ABI.
    raw=b'ababaaabbabaaababbabaababbab';off=(0,len(raw))
    P=NativeMulti('./libmultitransducer.so',inc,raw,off,2**28,60)
    try:
        G=[];act=0;calls=0;termchecks=0
        for g in range(P.group_count):
            z,rec,r=P.group(g);G.append(Group(tuple(zip(z[::2],z[1::2])),len(rec),eqceil(r.hi)))
            if not z:
                for q in rec:act|=mask4(q.full)&~mask4(q.forbidden)
        def wire(p,q):return tmg_wire(inc,p,q.numerator,q.denominator)
        def size(p,q):return 4+len(put(len(inc)))+len(inc)+len(put(2*len(p)))+2*len(p)+len(put(q.numerator))+len(put(q.denominator))
        def floor(k):return 8*(4+len(put(len(inc)))+len(put(2*k))+2*k+2)
        current={}
        def summarize(p):
            nonlocal calls;calls+=1;q=P.query(p);current[p]=int(q.terms)
            return Summary(pair(q.D),pair(q.debit.M),pair(q.debit.E),int(q.terms),eqceil(q.cheap_bound.hi))
        def terms(p):
            nonlocal termchecks;T=P.terms(p,current[p]);termchecks+=len(T);next_indices(T);return T
        # Permit all source candidate paths despite small manufactured fee
        # signal; test summary/cheap_upper and exact native terms regardless.
        gen=Generator(G,act,floor,F(-10**6));q=select(gen,summarize,terms,wire,len(inc),10,10000,100000,wire_length=size)
        assert calls>0
        p=((97,98),);S=summarize(p);T=terms(p);assert S.count==len(T) and S.cheap_upper>=0
        if q['best'] is not None:
            x=q['best'];assert tmg_read(x['wire'])[1]==mapwire(x['pairs']);assert len(x['wire'])==size(x['pairs'],x['rate'])
        return dict(native_groups=P.group_count,summary_calls=calls,term_records_checked=termchecks,selector=q['counts'],structural_complete=q['generator']['complete'])
    finally:P.close()
if __name__=='__main__':print(test())
