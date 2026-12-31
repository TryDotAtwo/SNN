"""Actual new independent raw interface state-birth demonstration.
Fresh nested prior FIT only; old validation closed; exact raw+wire edits.
"""
import time,math,json,hashlib,resource
from collections import Counter
from fractions import Fraction as F
import pretrain_native_fst_20261231 as T
import pretrain_native_fst_constraints_20261231 as C
import pretrain_native_fst_diagnostic_20261231 as D
import pretrain_native_fst_constraints_diagnostic_20261231 as CD
import pretrain_fst_native_edit_20261231 as E
import pretrain_tied_categorical_subset_20261231 as X

def pick_previous(screen,excluded):
    R=[r for r in screen['groups'] if tuple(r['key_hex']) not in excluded and r['K_noise']>1]
    if not R:return None
    # Same predeclared structural priority, prior FIT-only evidence,
    # no reevaluation of old heldout or known operation name.
    return max(R,key=lambda r:(-r['K_noise'],F(r['obs']-r['E0'],r['obs']),r['history_gap'],-r['solver_vars'],-r['o']))

def full(raw,M,key,marker):
    R=raw.all_ratios(M);j,(ll,L),checks=raw.gate(R);w=D.outer(M,key,marker,j);return R,j,ll,L,w,checks

def run(screen,seconds):
    t=time.perf_counter();Docs,h=T.read_docs('gsm8k_train.jsonl');assert h=='182ebeaf47d111f57c1768d0feb4b8837126a735c5d8c53cadbe481cee99cbc4'
    chosen=pick_previous(screen,{('2b','3d','3c')}) # already acquired frozen interface, exclude to avoid target tuning
    if chosen is None:return dict(status='no independent structural candidate')
    key=tuple(bytes.fromhex(x) for x in chosen['key_hex']);o=chosen['o'];A=T.events(Docs,*key)
    fit=[z for z in A if E.fit3(z)];val=[z for z in A if E.val3(z)]
    assert all(C.inner_fit(z) for z in fit+val);assert set((x.a,x.b) for x in fit).isdisjoint((x.a,x.b) for x in val)
    marker_counts=Counter(z.next_byte for z in fit if z.next_byte is not None and z.next_byte not in T.AI)
    if not marker_counts:return dict(status='no native marker',key=chosen['key_hex'])
    marker=max(marker_counts,key=lambda x:(marker_counts[x],-x));B,order=D.unpackbase(open('gsm_base.bin','rb').read());cache={}
    raw=E.RawSet(Docs,fit,marker,B,order,cache);I=E.Index(raw,o);Ex=raw.examples();Q=T.qcounts(Ex)
    if not Ex:return dict(status='empty native compatible fields')
    M,repr_=C.shared_simple(Ex,o,Q,'U');R,j,ll,L,w,checks=full(raw,M,key,marker);cur=E.Current(I,M,j,key,marker)
    initial=dict(raw_gain=cur.ll,raw_net=cur.ll-8*len(cur.wire)*math.log(2),wire=len(cur.wire),gate=j,repr=repr_)
    print(json.dumps({'preregistered_independent_interface':chosen['key_hex'],'orientation':o,'fit':len(fit),'val':len(val),
        'raw_counts':dict(raw.counts),'overlap':raw.overlap,'trie_nodes':len(I.S),'initial':initial}),flush=True)
    cur,tr=E.train(cur,seconds)
    # Strong previous-compatible simple controls, same new FIT only. Exact
    # conditional priced orientation screen, true raw gate afterwards.
    q=time.perf_counter();Em=T.Emissions(Q);BO,ss=T.screen(Ex,Em);old=BO[0];row_s=time.perf_counter()-q
    BS,shared_s=CD.simple_shared_screen(Ex,Q);sm=BS[0]
    models=[('initial',M),('learned',cur.M),('simple_row',old),('simple_shared',sm),
            ('literal_row',T.fit_tuple(old,Ex)),('literal_shared',T.fit_tuple(sm,Ex))]
    pu=CD.prefix_upper(Docs,fit,marker,B,order,cache,Q,len(I.S))
    if not pu['cannot_pay']:models.append(('prefix',T.Merge(I.S,Em,o).finish()))
    reports={};best=None;frozen={}
    for name,m in models:
        R,j,ll,L,w,checks=full(raw,m,key,marker);price=8*len(w)
        k,b,g,m1=CD.unpack_outer(w);assert (k,b,g)==(key,marker,j) and m1.pack()==m.pack()
        r=dict(kind=m.kind if isinstance(m,T.Model) else 'literal',states=len(m.rows) if isinstance(m,T.Model) else len(m.base.rows),
             orientation=m.o,wire_bytes=len(w),sha256=hashlib.sha256(w).hexdigest(),gate=j,
             raw_fit_gain=ll,raw_fit_net=ll-price*math.log(2),raw_fit_pays=X.certificate(L,price,T.PREC)['sign']>0)
        reports[name]=r;frozen[name]=(m,j,L,w,price)
        if best is None or X.compare_ledgers(L,price,best[1],best[2],T.PREC)['sign']>0:best=name,L,price
        print(json.dumps({'frozen_fit':name,'result':r}),flush=True)
    winner=best[0] if X.certificate(best[1],best[2],T.PREC)['sign']>0 else None
    # Only after winner frozen, new nested exact-pair heldout.
    rawv=E.RawSet(Docs,val,marker,B,order,cache)
    for n,(m,j,L,w,p) in frozen.items():
        ll,A=rawv.raw(rawv.all_ratios(m),j);reports[n].update(raw_val_gain=ll,raw_val_net=ll-p*math.log(2))
    return dict(chosen_interface=chosen['key_hex'],orientation=o,fit_activations=len(fit),val_activations=len(val),
        fit_counts=dict(raw.counts),val_counts=dict(rawv.counts),overlap=raw.overlap,trie_nodes=len(I.S),
        initial=initial,training=tr,learned_states=cur.K,learned_wire=len(cur.wire),row_screen_s=row_s,
        shared_simple_screen=shared_s,prefix_upper=pu,model_results=reports,fit_selected=winner,
        artifact_hex={n:w.hex() for n,(m,j,L,w,p) in frozen.items() if n in {'learned',winner}},
        scope='Independent prior structural FIT interface excluding already acquired source. NFT3 nested pair split inside previous FIT only; old validations closed. Raw edit/gates exact + actual wire; no known arithmetic.',
        wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
