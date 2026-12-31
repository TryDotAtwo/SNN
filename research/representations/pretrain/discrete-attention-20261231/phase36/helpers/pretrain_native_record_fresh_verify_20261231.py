"""Post-fit RF1 deployment control, same observed prior FIT only. No
selection or reserve. Full event replay and finite exact byte-law proof
controls on first actual matching fields; cold shared WB cache cost.
"""
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_key_deploy_20261231 as O
import pretrain_native_record_fresh_deploy_20261231 as R

def fields(d,S):
    start=0
    for t,b in enumerate(d):
        if b in S:yield start,t+1,d[start:t],True,b;start=t+1
    if start<len(d):yield start,len(d),d[start:],False,None

def verify_old(g,h,d,p):
    # Prior independent exact field-event compiler for incumbent vs new mass.
    A=X.Arithmetic(p);B=R.FieldBase(g,h,A);C=O.Offer(h);n=0
    for (a,b,y,cl,z),(a1,b1,ctx,pre,y1,c1,q) in zip(fields(d,g.S),X.events(g,d,A),strict=True):
        assert (a,b,y,cl)==(a1,b1,y1,c1)
        atom,j,_=C.offer();v=F(j,256) if atom is not None else F(0);hit=atom==y if cl else atom is not None and atom.startswith(y)
        q=A.add(A.mul(A.point(1-v),q),A.point(v*int(hit)))
        r=B.mass(y,cl)
        assert X.cmp(q[0],r[1])<=0 and X.cmp(r[0],q[1])<=0;n+=1
        if cl:
            B.finish(y,z)
            for x in d[a:b]:C.observe(x)
    return n

def exact_paths(g,w,d,palette_only=False):
    M=R.Model(g,w);checked={};n=0;t=perf_counter()
    # One first actual field with a nonempty-name exclusion for each selected
    # realized source class (incumbent and static); not chosen by score.
    for a,b,y,cl,delim in fields(d,g.S):
        if not cl:break
        source=M.site
        type0=None
        if source is not None and M.rate:
            if M.native is not None and M.native.kind==3:
                type0='palette_conditional' if M.E else 'palette_unconditioned'
            elif M.E and not palette_only:
                type0='static' if M.native is not None else 'incumbent'
        if type0 is not None and type0 not in checked:
            ne=len(M.E);want=M.event(y,True);h=(M.B.start+y)[-g.wb.order:]
            want*=M.B.wb.next(h,delim)/M.B.wb.stop(h)
            got=F(1)
            for x in y+bytes([delim]):
                P=M.next_law();assert sum(P.values(),F(0))==1 and min(P.values())>=0
                got*=P[x];M.observe(x);n+=1
            assert got==want
            checked[type0]=dict(field_offset=a,word_bytes=len(y),observed_prior_names=ne,positive_path=True)
        else:M.B.finish(y,delim);M.reset_onset()
        if palette_only and 'palette_conditional' in checked:break
        if palette_only and not any(s and q and R.Names(q).kind==3 for s,g,q in M.rows.values()) and 'palette_unconditioned' in checked:break
        if not palette_only and 'static' in checked and 'incumbent' in checked and ('palette_conditional' in checked or 'palette_unconditioned' in checked):break
        if not palette_only and not any(q.kind==3 for q in M.sources.values()) and len(checked)==2:break
    return dict(complete_next_law_calls=n,source_types=checked,seconds=perf_counter()-t)

def replay(D,g,wire,rows,p,expected):
    A=X.Arithmetic(p);W=R.WBMass(g);used=Counter();raw=A.one;maxima=Counter();n=0;t=perf_counter()
    for d in D:
        M=R.Model(g,wire,A,W)
        for a,b,y,cl,delim in fields(d,g.S):
            key=M.B.key;i=used[key];x=rows[key][i];used[key]+=1
            assert (x.word,x.closed)==(y,cl)
            if M.site:
                q=M.B.mass(y,cl);P=M.whole_field(y,cl,delim);v=A.div(P,q);raw=A.mul(raw,v)
            elif cl:M.B.finish(y,delim);M.reset_onset()
            else:M.prefix=y
            n+=1
        for k,v in M.B.peak().items():maxima[k]=max(maxima[k],v)
        maxima['source_query_cache_records']=max(maxima['source_query_cache_records'],sum(len(q.cache) for q in M.sources.values()))
        maxima['source_query_cache_key_payload']=max(maxima['source_query_cache_key_payload'],sum(sum(map(len,q.cache)) for q in M.sources.values()))
    assert n==sum(map(len,rows.values())) and all(used[k]==len(q) for k,q in rows.items())
    assert X.cmp(raw[0],expected[1])<=0 and X.cmp(expected[0],raw[1])<=0
    return dict(fields=n,raw=raw,raw_log_diagnostic=A.log(raw),exact_enclosures_overlap=True,
                whole_field_cold_shared_cache_seconds=perf_counter()-t,enddoc_peak_logical=maxima,
                wb_probability_records=len(W.cache),wb_word_records=len(W.wordcache),wb_set_records=len(W.setcache),dyadic_input_cache_records=len(A.cached))
