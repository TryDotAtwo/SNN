"""Constructed control for exact tied scoring using actual frozen JCG1.
No dataset load or model fit/evaluation. Requires actual frozen checkpoint and the
pre-existing experiment JCG1 provider dependencies on the import path.
"""
import sys,time,hashlib,json,collections
from pathlib import Path
from fractions import Fraction as F
from renew_abi import Trace,Corpus
from renew_poly import paths,choose

DOC=b"1 and 2. <<1+2=3>>\n1 and 2. <<1+2=3>>\n1 and 2. <<1+2=3"
SHA="d81624827683e702d5a8ab12eafc008a9441529f01248e3287fde46463568490"
def values(t,e):
    if e[0]=='gate':return list(range(1,257))
    if e[0]=='base':return list(range(1,256))
    # Fixed finite 8-bit proposal menu plus incumbent. Not all variable-length counts.
    return sorted(set(range(256))|{t.incumbent(e)})
def reprkey(e):
    if e[0]=='base':return [e[0],None if e[1] is None else e[1].hex(),e[2]]
    if e[0]=='shape':return [e[0],list(e[1]),e[2]]
    return list(e)
def run(wire,root):
    assert len(wire)==9330 and hashlib.sha256(wire).hexdigest()==SHA
    st=time.perf_counter();t=Trace(DOC,wire,root);B=Corpus([t]);prep=time.perf_counter()-st
    assert t.baseline==t.production(('off',),0)
    X=list(B.coordinates());stats=collections.defaultdict(collections.Counter);time_a=time_d=0.
    # All raw-likelihood-dependent installed coordinates, including pseudocount
    # shape cells whose fitted count was absent. Unaffected wire-only edits out of menu.
    for e in X:
        v=values(t,e);st=time.perf_counter();a,f=B.vector(e,v,priced=True);ta=time.perf_counter()-st
        st=time.perf_counter();d,g=B.vector(e,v,'direct',priced=True);td=time.perf_counter()-st
        assert a==d
        o=t.incumbent(e);assert a[v.index(o)]==1
        z=stats[e[0]];z['coordinates']+=1;z['candidate_scores']+=len(v)
        z['adaptive_sec']+=ta;z['direct_sec']+=td
        for h in f:
            z['dependency_sites']+=h.log['dependency_sites']
            z['touched_raw_vertices']+=h.log['touched_raw_vertices']
            z['untouched_components']+=h.log['untouched_components']
            for k in ('one_use','poly','direct','stored_coefficients','unique_polynomial_factors','contract_pairs','eliminated'):
                z[k]+=h.log[k]
            z['max_degree']=max(z['max_degree'],h.log['max_degree'])
        time_a+=ta;time_d+=td
    # Independent exact production path and actual reserialized wire checks at
    # preidentified representative gate/root/override and count cells (including absent).
    G=[('gate',j)for j in t.M.order]
    for mode in (True,False):
        z=[e for e in X if e[0]=='base' and (e[1] is None)==mode];assert z
        G.append(min(z,key=lambda e:(-len(t.footprint(e)),str(e))))
    for mode in (True,False):
        z=[e for e in X if e[0]=='shape' and (e[2] in t.count_rows[e[1]])==mode];assert z
        G.append(min(z,key=lambda e:(-t.incumbent(e),str(e))))
    independent=reloads=0;points=[]
    for e in G:
        v=values(t,e);fam=t.family(e,v);assert t.edited_wire(e,t.incumbent(e))==wire
        for x in sorted({v[0],v[len(v)//2],v[-1],t.incumbent(e)}):
            raw=fam.exact(t.at(e,x))*t.baseline
            assert raw==t.production(e,x);independent+=1
            w=t.edited_wire(e,x)
            assert len(w)==len(wire)+t.wire_delta(e,x)
            # Full release of native/CGM interpreter on the hypothetical physical wire.
            assert Trace(DOC,w,root).baseline==raw;reloads+=1
        a,_=B.vector(e,v,priced=True);j=max(range(len(v)),key=lambda i:(a[i],-i))
        y,r,L=B.best_grid(e,v);assert (y,r)==(v[j],a[j])
        points.append(dict(key=reprkey(e),grid=len(v),code_interval_choose=L,
                           incumbent=t.incumbent(e),max_degree=fam.log['max_degree'],
                           touched_raw_vertices=fam.log['touched_raw_vertices'],
                           dependency_sites=fam.log['dependency_sites']))
    return dict(scope="one constructed document, no FIT/DEV/TEST, only likelihood arithmetic",sha256=SHA,wire_bytes=len(wire),
                provider_wire_bytes=len(t.provider),base_wire_bytes=len(t.base),raw_hex=DOC.hex(),raw_bytes=len(DOC),trace=dict(t.count),trace_prep_sec=prep,
                likelihood_dependent_coordinates=len(X),stats={k:dict(z)for k,z in stats.items()},candidate_scores=sum(z['candidate_scores']for z in stats.values()),
                adaptive_editor_sec=time_a,direct_factorized_editor_sec=time_d,total_ratio_including_shared_prep=(time_d+prep)/(time_a+prep),
                independent_production_score_checks=independent,physical_wire_reloads=reloads,representative_exact_choices=points)
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2])),sort_keys=True))
