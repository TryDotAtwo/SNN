"""One-shot frozen RF1 chronological transfer. Authorized public Retrosheet
2025 regular-season archive; exact prior one-hash-selected-game-per-member
protocol. No model fit, no old reserve, no raw body output or disk writes.
"""
from pathlib import Path
import urllib.request,zipfile,io,hashlib,json,time,resource
from fractions import Fraction as F
from collections import Counter
import pretrain_native_record_key_fit_20261231 as Old
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_fresh_deploy_20261231 as R

URL='https://www.retrosheet.org/events/2025eve.zip'
META=dict(content_length='2529221',last_modified='Fri, 11 Dec 2026 19:13:31 GMT',etag='"2697c5-662607ce1168d"')
FIT_BASE='12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b'
OH='83c8b20b5aec81be54c0eca107c5b852731d9f43d6dd823d139a1843885f2f35'
FRESH='d96a39d307d726ca289961458bc264def2b292f1fa42189b9d9c420c0ea44785'
DIRECT='3d13c054667a16b5694d78fd90f08eca980d849ccf22ca364376eb6f19dce0aa'

def sha(b):return hashlib.sha256(b).hexdigest()
def read_panel():
    t=time.perf_counter()
    req=urllib.request.Request(URL,headers={'If-Match':META['etag'],'If-Unmodified-Since':META['last_modified']})
    with urllib.request.urlopen(req,timeout=60) as f:
        got=dict(content_length=f.headers.get('Content-Length'),last_modified=f.headers.get('Last-Modified'),etag=f.headers.get('ETag'))
        if f.url!=URL or f.status!=200 or got!=META:raise ValueError('official archive version changed before body')
        b=f.read(int(META['content_length'])+1)
    if len(b)!=int(META['content_length']):raise ValueError('archive length mismatch')
    download=time.perf_counter()-t;t=time.perf_counter()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        D=[];manifest=[];preamble=0;selected=set()
        for member in sorted(n for n in z.namelist() if n.upper().endswith(('.EVA','.EVN'))):
            games=[];g=None
            for row in z.read(member).splitlines(keepends=True):
                if row.startswith(b'id,'):
                    if g is not None:games.append((ident,b''.join(g)))
                    ident=row.rstrip(b'\r\n')[3:];g=[]
                if g is None:preamble+=len(row)
                else:g.append(row)
            if g is not None:games.append((ident,b''.join(g)))
            if games:
                gid,d=min(games,key=lambda q:(hashlib.sha256(q[0]).digest(),q[0]))
                if gid in selected:raise ValueError('duplicated selected game identifier')
                selected.add(gid);D.append(d)
                manifest.append(dict(member=member,eligible_games=len(games),selected_game_id_sha=sha(gid),bytes=len(d),doc_sha=sha(d)))
        if not D:raise ValueError('no eligible regular season event members')
    frame=hashlib.sha256()
    for d in D:frame.update(len(d).to_bytes(8,'little'));frame.update(d)
    return D,dict(source_url=URL,source_metadata=META,zip_sha=sha(b),zip_bytes=len(b),year=2025,eligible_members=len(D),eligible_games=sum(z['eligible_games'] for z in manifest),
                  selected_games=len(D),selected_bytes=sum(map(len,D)),frame_sha_len8LE=frame.hexdigest(),excluded_preamble_bytes=preamble,
                  members=manifest,download_seconds=download,panel_extract_seconds=time.perf_counter()-t)

def fields(d,S):
    a=0
    for b,x in enumerate(d):
        if x in S:yield d[a:b],True,x;a=b+1
    if a<len(d):yield d[a:],False,None

def summary(A,q,code=0):
    net=A.shift(q,-8*code)
    return dict(ratio=q,log_diagnostic=A.log(q),code_delta_bytes=code,priced_ratio=net,
                priced_log_diagnostic=A.log(net),positive_raw=X.cmp(q[0],A.one[1])>0,negative_raw=X.cmp(q[1],A.one[0])<0,
                positive_priced=X.cmp(net[0],A.one[1])>0,negative_priced=X.cmp(net[1],A.one[0])<0)

def validate_arms(g,oh,fresh,direct):
    h,FR=R.unpack(fresh);h0,DR=R.unpack(direct)
    if h!=oh or h0!=oh or set(FR)!=set(DR) or R.O.unpack(oh)[:2]!=(g.sep,g.tags):raise ValueError('frozen arms')
    delta={k for k in FR if FR[k]!=DR[k]}
    # This assertion verifies the previously frozen same-code comparison,
    # not a selection/filter based on 2025 data.
    if delta!={(9,4,1)}:raise ValueError('frozen arm difference')
    k=next(iter(delta));a,b=FR[k],DR[k]
    if a[:2]!=b[:2] or a[2][0]!=4 or b[2][0]!=3 or a[2][1:]!=b[2][1:]:raise ValueError('frozen palette/gate difference')

def score(D,g,oh,fresh,direct):
    validate_arms(g,oh,fresh,direct)
    A=X.Arithmetic(X.initial_precision(sum(map(len,D))));W=R.WBMass(g)
    absq=[A.one,A.one,A.one];rel=[A.one,A.one,A.one];count=Counter();onset=Counter();peak=Counter();per=[];t=time.perf_counter()
    for d in D:
        M=R.Model(g,fresh,A,W);N=R.Model(g,direct,A,W)
        # Same immutable baseline and deterministic updates from observed
        # raw history. Shared physical state valid for paired score; all
        # frozen native cached laws are pure observations of it.
        N.B=M.B;N.A=A;N.reset_onset()
        doc=[A.one,A.one,A.one];n=0
        for w,cl,delim in fields(d,g.S):
            assert M.B.key==N.B.key
            q=M.B.mass(w,cl);m=M.event(w,cl) if M.site else q
            z=m if M.site==N.site else N.event(w,cl)
            count['fields']+=1;count['censored']+=not cl;n+=1
            if M.site:
                onset[M.B.key]+=1;count['active_rows']+=1
                count['active_fresh_rate']+=bool(M.rate);count['active_direct_rate']+=bool(N.rate)
            if M.site!=N.site:
                count['difference_row_activations']+=1
                V=set(M.native.words);U=V-set(M.E)
                assert U==set(N.V) and M.rate==N.rate
                if not U:count['difference_exhausted']+=1
                elif cl:
                    count['difference_compatible']+=w in U
                    count['difference_outside_palette']+=w not in V
                    count['difference_excluded']+=w in V and w not in U
                else:count['difference_censored']+=1
            if not q[0][0] or not m[0][0] or not z[0][0]:raise ArithmeticError('positive law enclosure')
            v=A.div(m,q) if M.site else A.one
            u=A.div(z,q) if N.site else A.one
            # Common rows are mathematically identical on all raw
            # observed-history states; do not pay a rounding interval
            # for their ratio. On differing row, exact both laws.
            e=A.div(m,z) if M.site!=N.site else A.one
            for k,x in enumerate((v,u,e)):rel[k]=A.mul(rel[k],x);doc[k]=A.mul(doc[k],x)
            h=(M.B.start+w)[-g.wb.order:]
            x=A.point(W.next(h,delim)/W.stop(h)) if cl else A.one
            for k,p in enumerate((q,m,z)):absq[k]=A.mul(absq[k],A.mul(p,x))
            if cl:
                M.B.finish(w,delim);M.reset_onset();N.reset_onset()
        per.append(dict(bytes=len(d),fields=n,fresh_vs_oh=summary(A,doc[0]),direct_vs_oh=summary(A,doc[1]),fresh_vs_direct=summary(A,doc[2])))
        for k,v in M.B.peak().items():peak[k]=max(peak[k],v)
        peak['fresh_source_query_cache']=max(peak['fresh_source_query_cache'],sum(len(q.cache) for q in M.sources.values()))
        peak['direct_source_query_cache']=max(peak['direct_source_query_cache'],sum(len(q.cache) for q in N.sources.values()))
    logs=[A.log(x) for x in absq]
    for k,v in enumerate((rel[0],rel[1],rel[2])):
        a,b=(absq[1],absq[0]) if k==0 else (absq[2],absq[0]) if k==1 else (absq[1],absq[2])
        z=A.div(a,b)
        assert X.cmp(z[0],v[1])<=0 and X.cmp(v[0],z[1])<=0
    signs={k:dict(positive=sum(p[k]['positive_raw'] for p in per),negative=sum(p[k]['negative_raw'] for p in per),
                  unresolved_or_tie=sum(not p[k]['positive_raw'] and not p[k]['negative_raw'] for p in per)) for k in ('fresh_vs_oh','direct_vs_oh','fresh_vs_direct')}
    return dict(no_refit=True,p=A.p,docs=len(D),bytes=sum(map(len,D)),counts=count,onset_groups=[(k,v) for k,v in sorted(onset.items())],
                gain_fresh_vs_OH2=summary(A,rel[0],len(fresh)-len(oh)),gain_direct_vs_OH2=summary(A,rel[1],len(direct)-len(oh)),
                gain_fresh_vs_direct=summary(A,rel[2],len(fresh)-len(direct)),absolute_mass=dict(OH2=absq[0],RF1=absq[1],direct=absq[2]),
                absolute_log_diagnostic=dict(OH2=logs[0],RF1=logs[1],direct=logs[2]),per_doc=per,doc_signs=signs,
                enddoc_peak_logical=peak,wb_probability_cache=len(W.cache),wb_word_cache=len(W.wordcache),wb_set_cache=len(W.setcache),dyadic_input_cache=len(A.cached),
                paired_score_seconds=time.perf_counter()-t,peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                exact_ratio_absolute_consistency=True)

def run(path,oh,fresh,direct):
    t=time.perf_counter()
    if (len(oh),len(fresh),len(direct))!=(144,341,341) or (sha(oh),sha(fresh),sha(direct))!=(OH,FRESH,DIRECT):raise ValueError('frozen checkpoint digest')
    D0,_,_,g,base=Old.load(path)
    if len(base)!=84623 or sha(base)!=FIT_BASE:raise ValueError('frozen FIT-only base digest')
    validate_arms(g,oh,fresh,direct)
    load=time.perf_counter()-t;del D0
    D,manifest=read_panel()
    r=score(D,g,oh,fresh,direct)
    return dict(manifest=manifest,checkpoints=dict(OH2_head_sha=OH,RF1_head_sha=FRESH,direct_head_sha=DIRECT,OB1_sha=FIT_BASE,OH2_total_bytes=len(base)+len(oh),RF1_total_bytes=len(base)+len(fresh),direct_total_bytes=len(base)+len(direct)),FIT_base_reconstruct_seconds=load,score=r,total_seconds=time.perf_counter()-t)
