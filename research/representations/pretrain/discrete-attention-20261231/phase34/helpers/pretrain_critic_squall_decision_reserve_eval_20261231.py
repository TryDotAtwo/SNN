"""One-use independently authorized SQUALL reserved-group evaluation.
Only original strict evaluator eligibility; no raw reserve output artifact.
"""
import sys,os,json,hashlib,math,time,struct,base64,collections,concurrent.futures,resource
from pathlib import Path
from fractions import Fraction as F
import critic_squall_reserve_base as E
from multiworld_role_deploy import load
ROOT=E.ROOT
OLD=Path('squall_multiworld_independent_refined_full.bin')
NEW=Path('/tmp/asta_decision.H5PeyG/decision_wmp.bin')
SHAS=('3f4391e0dce9058f1b29f26d20b63aa7c1e15a2485468ab6b300ada4fec29a44','352624aee9a499ec6fb6e4811619cbe62b770f7b51308dbaeb2923d385a12e93')
TICKETS=([21,83,35,52,10,2,7,15,14,7,2,4,4],[21,116,35,19,10,2,7,15,14,7,2,4,4])
ARCH='567c92c8c1af4de4bb7eb12f35205f6be9e6b0b94586a848558547d51e842fe5'
ANN='ceb244393916dc035a2f71a784c634d6a5fd4595b63e05d3b2fa58883af4f5cd'
H=lambda x:hashlib.sha256(x).hexdigest()
JS=Path('critic_squall_reserve_js')
PARSER={'sql_parser.js':'e44ee0b43b9f9c9f01e6fa814ba830a18eaa0c0d','lexer.js':'8e111e610a1f058999d0932935c3bc610b57a35e','parser.js':'ec02cf224fe3b27ffeeea788786e810cd5071f62','nodes.js':'be464b9d08fdcff3d103a896281607e8d7d0b4e8','compiled_parser.js':'3ad263c446866b02f2617792bf5a2768fb8ad452'}
def armload():
    raw=[p.read_bytes()for p in (OLD,NEW)]
    assert tuple(map(H,raw))==SHAS and all(len(x)==8783 for x in raw)
    a,b=struct.unpack_from('<II',raw[0],4);assert (a,b)==(8624,147)
    assert raw[0][:12+a]==raw[1][:12+a] and sum(x!=y for x,y in zip(*raw))==2
    m,n=map(load,raw)
    assert (m.k,n.k)==TICKETS and m.P==n.P and m.F==n.F and m.theta==n.theta and m.noise==n.noise
    for p,h in PARSER.items():assert E.blob((JS/p).read_bytes())==h
    return m,n
def split():
    # Original exact split rule; read only reserve label rows into D.
    src=(ROOT/'manifest.json').read_bytes();assert H(src)=='065f19733215da6af9b906815416eeafca24847bb5e8dade8dc7d90d00ca3c9d'
    M=json.loads(src);G={};Q={}
    for t in M['tables']:
        g=t['content_group']
        if all(int.from_bytes(hashlib.sha256(s+g.encode()).digest(),'big')%5!=0 for s in (b'wtq-grouped-attention-v1',b'wtq-aggregate-v1')):
            G.setdefault(g,[]).append(t['path']);Q[t['path']]=t['queries']
    sides={g:int.from_bytes(hashlib.sha256(E.SALT+g.encode()).digest(),'big')%5!=0 for g in G}
    I={}
    for g,P in G.items():
        raw=(ROOT/P[0]).read_bytes();assert H(raw)==g
        assert all((ROOT/p).read_bytes()==raw for p in P[1:])
        I.setdefault(E.invariant(raw),[]).append(g)
    quarantine={g for P in I.values()if len({sides[g]for g in P})>1 for g in P}
    fit=sorted(g for g in G if sides[g]and g not in quarantine)
    rs=sorted(g for g in G if not sides[g]and g not in quarantine)
    P={p:g for g in rs for p in G[g]}
    meta={'prior_fit_groups':len(G),'invariant_groups':len(I),'quarantined_groups':len(quarantine),
          'fit_groups':len(fit),'fit_group_sha':H(''.join(fit).encode()),'reserve_groups':len(rs),'reserve_paths':len(P),
          'reserve_group_sha':H(''.join(rs).encode()),'reserve_queries':sum(Q[p]for p in P)}
    assert meta=={'prior_fit_groups':1073,'invariant_groups':1073,'quarantined_groups':0,'fit_groups':851,
                  'fit_group_sha':'025554db1144a16629660f17154405e66ff25b23aa34416bd1361978be15bc20',
                  'reserve_groups':222,'reserve_paths':222,'reserve_group_sha':'7ff38c4997a8d643d72ac52d7c7b92ab99bca5494a892bca203ac825a67c146c','reserve_queries':1775}
    raw=(ROOT/'training.tsv').read_bytes();assert H(raw)==M['train_sha']=='38ed908ab897d1df37852d2c96a2c6c9e0a0c4fa9306cbef912965ef7670b9d0'
    D={}
    for line in raw.splitlines()[1:]:
        a,_,y=line.rpartition(b'\t');i,q,k=a.split(b'\t');p=str(Path(k.decode()).with_suffix('.tsv'))
        if p in P:D[i.decode()]=(q,p,y,P[p])
    assert len(D)==meta['reserve_queries']
    return P,D,meta
def mode_tie(B):
    import heapq
    best=[F(0)]*258;best[257]=F(1);H0=[(-F(1),257)];done=set()
    while H0:
        p,v=heapq.heappop(H0);p=-p
        if p!=best[v]or v in done:continue
        done.add(v)
        if v==256:continue
        for u in range(257):
            if u in done:continue
            a=B.token(u,256 if v==257 else v)*p
            if a>best[u]:best[u]=a;heapq.heappush(H0,(-a,u))
    assert all(x>0 for x in best[:257])
    out=bytearray();u=256;seen=set()
    while B.token(u,256)!=best[u]:
        assert u not in seen;seen.add(u)
        y=next(y for y in range(256)if B.token(u,y)*best[y]==best[u]);out.append(y);u=y
    z=bytes(out);assert B.p(z)==best[256]and z==B.mode()
    return z
def free_predict(B,G,alpha,prior,mode):
    # NO target parameter. Finite union support + true tie-min base mode.
    p=collections.defaultdict(F);b=prior[0]
    for a,g in zip(prior[1:],G):
        b+=a*(1-alpha)
        for z,v in g.items():
            if a and v:p[z]+=a*alpha*v
    assert b>0 and b+sum(p.values())==1
    p.setdefault(mode,F(0))
    y=max(sorted(p),key=lambda z:p[z]+b*B.p(z))
    return y,p,b
def verify():
    m,n=armload();mode=mode_tie(m.B);a=F(m.noise,256)
    for q,T in [(b'what number',b'name\tvalue\na\t1\nb\t2\n'),(b'which row',b'x\ty\nalpha\tbeta'),(b'',b'one\na\n')]:
        G=m.world(q,T);assert G==n.world(q,T)
        for f in (m,n):
            y,p,b=free_predict(f.B,G,a,f.prior(q),mode)
            assert y==f.predict(q,T)
            for z in (y,b'not in table',b''):
                assert p.get(z,F(0))+b*f.B.p(z)==f.probability(q,T,z)
    print('FREE ABI invented controls PASS',flush=True)
def balanced(v):
    v=list(v)
    while len(v)>1:v=[v[i]*v[i+1]if i+1<len(v)else v[i]for i in range(0,len(v),2)]
    return v[0]if v else 1
def exactsign(r):
    n=balanced(x.numerator for x in r);d=balanced(x.denominator for x in r)
    return {'sign':(n>d)-(n<d),'numerator_bits':n.bit_length(),'denominator_bits':d.bit_length()}
def logp(x):return math.log(x.numerator)-math.log(x.denominator)
def run():
    import subprocess
    st=time.perf_counter();m,n=armload();mode=mode_tie(m.B);alpha=F(m.noise,256)
    freeze={'arms':[{'sha256':h,'bytes':8783,'tickets':t}for h,t in zip(SHAS,TICKETS)],'source_pin':E.PIN,
            'archive_sha256':ARCH,'parser_blobs':PARSER,'compiler_sha256':H((JS/'compile.js').read_bytes()),
            'evaluator_sha256':H(Path(__file__).read_bytes()),'base_evaluator_sha256':H(Path(E.__file__).read_bytes())}
    # Freeze and exclusive one-use marker BEFORE any reserved labels/tables.
    with Path('critic_squall_decision_reserve.started').open('x')as f:json.dump(freeze,f,sort_keys=True)
    P,D,meta=split();print('SPLIT',meta,flush=True)
    meta.update(E.archive());assert meta['archive_sha']==ARCH
    T=[];tables={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as ex:
        for a,b in ex.map(E.safe_table_load,sorted(P.items())):
            T.append(a)
            if b is not None:tables[a['path']]=b
    structure=dict(collections.Counter(a.get('exclude','OK')for a in T));print('STRUCTURE',structure,flush=True)
    ann,am=E.get_annotations(D);assert am['annotation_source_sha']==ANN
    reason=collections.Counter();requests=[];good={}
    for i,(q,p,y,g)in D.items():
        if p not in tables:reason['table_excluded']+=1;continue
        if i not in ann:reason['no_squall_annotation']+=1;continue
        a=ann[i];J,cols,rows,W=tables[p]
        if a['tbl']!=E.tid(p):reason['annotation_table_id']+=1;continue
        ac=a['columns']
        if len(ac)==len(rows[0])+2 and [E.norm(str(z[0]))for z in ac[:2]]==['id','agg']:ac=ac[2:]
        if len(ac)!=len(rows[0]) or any(E.norm(str(z[0]))!=E.norm(E.unescape(x))for z,x in zip(ac,rows[0])):
            reason['annotation_header_alignment']+=1;continue
        if b'|'in y:reason['multitarget_factual']+=1;continue
        requests.append(dict(id=i,sql=' '.join(x[1]for x in a['sql']),is_list=J['is_list']));good[i]=(q,p,y,g)
    proc=subprocess.run(['node',str(JS/'compile.js')],input=json.dumps(requests),text=True,capture_output=True,timeout=90,check=True)
    compiled=json.loads(proc.stdout);assert set(compiled)==set(good)
    # Strict evaluator-only extraction in RAM. No target-dependent admission after these rules.
    worlds=[];C=collections.Counter();groupids=set();eligible_ids=[];digest=hashlib.sha256()
    def adddigest(x):digest.update(len(x).to_bytes(8,'big'));digest.update(x)
    for i,(q,p,y,g)in good.items():
        sql=compiled[i]
        if sql is None:reason['official_compile']+=1;continue
        J,cols,rows,W=tables[p];a,err=E.execute(sql,W[0],cols)
        if err:reason['factual_'+err]+=1;continue
        if a!=y:reason['factual_raw_mismatch']+=1;continue
        ys=[a];why=None
        for w in W[1:]:
            z,e=E.execute(sql,w,cols)
            if e:why=e;break
            ys.append(z)
        if why:reason['intervention_'+why]+=1;continue
        C['eligible_questions']+=1;C['all_worlds']+=len(W);C['answer_changes']+=sum(z!=y for z in ys[1:]);C['questions_any_change']+=int(any(z!=y for z in ys[1:]))
        C['distinct_world_input']+=len(set(w[0]for w in W));groupids.add(g);eligible_ids.append(i)
        C['worlds_original']+=1;C['worlds_altered']+=len(W)-1
        worlds.append((g,q,tuple((w[0],z)for w,z in zip(W,ys))))
        adddigest(g.encode());adddigest(q)
        for w,z in zip(W,ys):adddigest(w[0]);adddigest(z)
    assert C['eligible_questions']+sum(reason.values())==len(D)
    material=time.perf_counter()-st;print('ELIGIBLE',dict(C),'excluded',dict(reason),flush=True)
    # Exact independent free output evaluation. Components shared solely due identical frozen ABI.
    A=[collections.Counter(),collections.Counter()];pairs=collections.defaultdict(collections.Counter);group_pair=collections.Counter()
    nll=[collections.defaultdict(list),collections.defaultdict(list)];joint=[[],[]];rel=[];jointrel=[]
    world_sec=map_sec=0.;shared_counter=0
    for k,(g,q,W)in enumerate(worlds):
        pri=[m.prior(q),n.prior(q)];corr=[True,True];Cprod=[F(1)]*len(pri[0])
        for j,(T,y)in enumerate(W):
            a=time.perf_counter();G=m.world(q,T);world_sec+=time.perf_counter()-a;shared_counter+=1
            # Prediction does not take y. Score y only after fixed output selected.
            aa=time.perf_counter();p=[];win=[]
            for b,f in enumerate((m,n)):
                z,atoms,base=free_predict(f.B,G,alpha,pri[b],mode);p0=atoms.get(y,F(0))+base*f.B.p(y);assert p0>0
                w=z==y;win.append(w);p.append(p0)
                keys=['all','original'if j==0 else'altered']
                if j:keys+=['changed'if y!=W[0][1]else'unchanged']
                for h in keys:A[b][h+'_n']+=1;A[b][h+'_correct']+=int(w);nll[b][h].append(-logp(p0))
                corr[b]&=w
            map_sec+=time.perf_counter()-aa
            by=m.B.p(y);r=[by]+[(1-alpha)*by+alpha*x.get(y,F(0))for x in G]
            Cprod=[a*b for a,b in zip(Cprod,r)]
            rel.append(p[1]/p[0])
            for h in ['all','original'if j==0 else'altered']+(['changed'if y!=W[0][1]else'unchanged']if j else[]):
                pairs[h]['new_only'if win[1]and not win[0] else'old_only'if win[0]and not win[1] else'both_correct'if win[0] else'both_wrong']+=1
        J=[sum(a*b for a,b in zip(x,Cprod))for x in pri];assert min(J)>0
        jointrel.append(J[1]/J[0])
        for b in range(2):A[b]['groups_n']+=1;A[b]['groups_all_correct']+=int(corr[b]);joint[b].append(-logp(J[b]))
        group_pair['new_only'if corr[1]and not corr[0] else'old_only'if corr[0]and not corr[1] else'both_correct'if corr[0]else'both_wrong']+=1
    stats=[]
    for b in range(2):
        stats.append({'arm':['old','decision'][b],'sha256':SHAS[b],'wire_bytes':8783,'counts':dict(A[b]),
                      'marginal_nll_nats':{h:math.fsum(x)for h,x in nll[b].items()},
                      'shared_latent_joint_nll_nats':math.fsum(joint[b])})
        assert A[b]['all_n']==C['all_worlds'] and A[b]['groups_n']==len(worlds)
    exact=exactsign(rel);sj=exactsign(jointrel)
    out={'freeze':freeze,'data':meta,'annotations':am,'structural_tables':structure,'excluded':dict(reason),
         'eligible':dict(C),'eligible_content_groups':len(groupids),'eligible_id_digest':H('\n'.join(sorted(eligible_ids)).encode()),
         'neutral_world_stream_sha256':digest.hexdigest(),'arms':stats,'paired':{h:dict(x)for h,x in pairs.items()},
         'paired_groups':dict(group_pair),'exact_marginal_likelihood_new_vs_old':exact,
         'exact_shared_latent_joint_new_vs_old':sj,'world_component_calls_shared':shared_counter,
         'materialization_sec':material,'world_component_sec':world_sec,'pair_map_and_nll_sec':map_sec,
         'total_sec':time.perf_counter()-st,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         'scope':'one reserved original content-group split from official TRAIN, strict evaluator-only scalar SQL-derived labels, independent q/T free complete MAP, no target models/features, no official unseen/test, no raw reserve persisted; shared-latent joint diagnostic not deployed independent law'}
    Path('critic_squall_decision_reserve_result.json').write_text(json.dumps(out,indent=2,sort_keys=True))
    print(json.dumps(out,sort_keys=True),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['verify']:verify()
    else:
        assert sys.argv[1:]==['--authorized-one-use']
        run()
