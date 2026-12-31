"""Independent evaluator-only SQUALL TRAIN preflight; no reserve/SQL exposed."""
import json,hashlib,re,sqlite3,urllib.request,concurrent.futures,unicodedata,subprocess,tempfile,sys,time,math
from pathlib import Path
PIN='ee6dda91eacafd5ee800eb3fdc5d3a6575dc47e7'
ROOT=Path('wikitablequestions_v102_train')
URL='https://raw.githubusercontent.com/tzshi/squall/'+PIN+'/'
SALT=b'squall-multiworld-v1'
CAP=8
def H(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
import zipfile,io,resource
ZIP=None;PREFIX=None
def archive():
    global ZIP,PREFIX
    url='https://codeload.github.com/tzshi/squall/zip/'+PIN
    limit=150000000
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'research-validation/1.0'}),timeout=120)as r:
        assert r.status==200
        n=r.headers.get('Content-Length')
        if n is not None:assert int(n)<=limit
        raw=r.read(limit+1)
    assert len(raw)<=limit
    ZIP=zipfile.ZipFile(io.BytesIO(raw));prefixes={v.split('/')[0]for v in ZIP.namelist()}
    assert len(prefixes)==1;PREFIX=next(iter(prefixes))+'/'
    assert ZIP.getinfo(PREFIX+'data/squall.json').file_size==48997016
    return dict(archive_sha=H(raw),archive_compressed_bytes=len(raw),archive_members=len(ZIP.namelist()))
def get(p,limit=60000000):
    assert ZIP is not None and (p=='data/squall.json' or re.fullmatch(r'tables/(?:db|json)/\d+_\d+\.(?:db|json)',p))
    i=ZIP.getinfo(PREFIX+p);assert i.file_size<=limit
    return ZIP.read(i)
def invariant(raw):
    R=[tuple(x.split(b'\t'))for x in raw.splitlines()]
    assert R and all(len(r)==len(R[0])for r in R)
    return (R[0],len(R),tuple(tuple(sorted(r[j]for r in R[1:]))for j in range(len(R[0]))))
def chosen():
    M=json.load(open(ROOT/'manifest.json'));G={};Q={}
    for t in M['tables']:
        g=t['content_group']
        if all(int.from_bytes(hashlib.sha256(s+g.encode()).digest(),'big')%5!=0 for s in (b'wtq-grouped-attention-v1',b'wtq-aggregate-v1')):
            G.setdefault(g,[]).append(t['path']);Q[t['path']]=t['queries']
    sides={g:int.from_bytes(hashlib.sha256(SALT+g.encode()).digest(),'big')%5!=0 for g in G}
    I={}
    for g,P in G.items():
        raw=(ROOT/P[0]).read_bytes();assert H(raw)==g
        assert all((ROOT/p).read_bytes()==raw for p in P[1:])
        I.setdefault(invariant(raw),[]).append(g)
    quarantine={g for P in I.values()if len({sides[g]for g in P})>1 for g in P}
    P=sorted(g for g in G if sides[g]and g not in quarantine)
    R=sorted(g for g in G if not sides[g]and g not in quarantine)
    paths={p:g for g in P for p in G[g]};reserve={p:g for g in R for p in G[g]}
    panel=sorted((g for g in G if sides[g]),key=lambda g:hashlib.sha256(b'squall-preflight-v1'+g.encode()).digest())[:CAP]
    assert all(g in P or g in quarantine for g in panel)
    D={};raw=(ROOT/'training.tsv').read_bytes();assert H(raw)==M['train_sha']
    for line in raw.splitlines()[1:]:
        a,_,y=line.rpartition(b'\t');i,q,k=a.split(b'\t');p=str(Path(k.decode()).with_suffix('.tsv'))
        if p in paths:D[i.decode()]=(q,p,y,paths[p])
    assert len(D)==sum(Q[p]for p in paths)
    meta=dict(prior_fit_groups=len(G),prospective_fit_groups=sum(sides.values()),prospective_reserve_groups=len(G)-sum(sides.values()),
      invariant_groups=len(I),quarantined_groups=len(quarantine),quarantined_queries=sum(Q[p]for g in quarantine for p in G[g]),
      fit_groups=len(P),fit_paths=len(paths),fit_queries=len(D),fit_group_sha=H(''.join(P).encode()),
      reserve_groups=len(R),reserve_paths=len(reserve),reserve_queries=sum(Q[p]for p in reserve),reserve_group_sha=H(''.join(R).encode()),
      preflight_groups_retained=sum(g in P for g in panel),quarantine_sha=H(''.join(sorted(quarantine)).encode()))
    return paths,D,meta
def tid(p):
    m=re.fullmatch(r'csv/(\d+)-csv/(\d+)\.tsv',p);assert m
    return '_'.join(m.groups())
def unescape(b):
    return b.decode('utf8').replace(r'\n','\n').replace(r'\p','|').replace('\\\\','\\')
def escape(s):
    return s.replace('\\','\\\\').replace('\n',r'\n').replace('|',r'\p').encode()
def norm(s):
    s=''.join(c for c in unicodedata.normalize('NFKD',s)if unicodedata.category(c)!='Mn')
    s=re.sub(r"[‘’´`]", "'",s);s=re.sub(r'[“”]','"',s);s=re.sub(r'[‐‑‒–—−]','-',s)
    while True:
        old=s;s=re.sub(r'((?<!^)\[[^\]]*\]|\[\d+\]|[•♦†‡*#+])*$','',s.strip())
        s=re.sub(r'(?<!^)( \([^)]*\))*$','',s.strip());s=re.sub(r'^"([^"]*)"$',r'\1',s.strip())
        if s==old:break
    if s.endswith('.'):s=s[:-1]
    return re.sub(r'\s+',' ',s).lower().strip()
def quote(s):
    assert re.fullmatch(r'[A-Za-z0-9_]+',s)
    return '"'+s+'"'
def connect(b):
    c=sqlite3.connect(':memory:');c.deserialize(b);return c
def auth(action,a,b,d,e):
    if action in (sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION,sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY
def table_load(item):
    p,g=item;raw=(ROOT/p).read_bytes();assert H(raw)==g
    rows=[x.split(b'\t')for x in raw.splitlines()];N=len(rows)-1;C=len(rows[0])
    assert N>0 and all(len(r)==C for r in rows)
    if raw!=b'\n'.join(b'\t'.join(r)for r in rows)+(b'\n'if raw.endswith(b'\n')else b''):return dict(path=p,group=g,exclude='raw_line_format'),None
    t=get('tables/json/'+tid(p)+'.json',2000000);b=get('tables/db/'+tid(p)+'.db',2000000)
    J=json.loads(t);co=connect(b)
    names=[x[0]for x in co.execute("select name from sqlite_master where type='table'")]
    meta=dict(path=p,id=tid(p),group=g,db_blob=blob(b),json_blob=blob(t),rows=N,cols=C)
    if names!=['w'] or any(J['is_list'].values()):
        return meta|{'exclude':'list_or_multiple_table'},None
    cur=co.execute('select * from w order by id');cols=[x[0]for x in cur.description];A=cur.fetchall()
    if len(A)!=N or 'id' not in cols or 'agg' not in cols:
        return meta|{'exclude':'row_alignment'},None
    i=cols.index('id');j=cols.index('agg');ids=[a[i]for a in A]
    if not all(a[j]==0 for a in A)or not all(isinstance(x,int)for x in ids)or ids!=list(range(ids[0],ids[0]+N)):
        return meta|{'exclude':'nonordinary_or_id_alignment'},None
    groups=[[]for _ in range(C)]
    for k,name in enumerate(cols):
        if name in ('id','agg'):continue
        m=re.fullmatch(r'c(\d+)(?:_.*)?',name)
        if not m or not 1<=int(m[1])<=C:return meta|{'exclude':'unknown_column_bundle'},None
        groups[int(m[1])-1].append(k)
    if not all('c'+str(z+1)in [cols[k]for k in a]for z,a in enumerate(groups)):
        return meta|{'exclude':'base_column_missing'},None
    # Exact input alignment after the published evaluator's textual normalizer.
    mismatch=0
    for r,a in zip(rows[1:],A):
        for z,x in enumerate(r):
            u=a[cols.index('c'+str(z+1))]
            if u is None or norm(unescape(x))!=norm(str(u)):mismatch+=1
    meta['base_cell_mismatch']=mismatch
    if mismatch:return meta|{'exclude':'base_cell_alignment'},None
    if len(J['headers'])!=C+2:return meta|{'exclude':'header_shape'},None
    # Header names checked against annotations later; all pool members retain
    # exact raw table bytes. DB column identities and typed fields are pinned.
    meta['header_normalized_match']=sum(norm(unescape(x))==norm(str(y))for x,y in zip(rows[0],J['headers'][2:]))
    # Each world moves the entire typed bundle, preserving id/agg at each position.
    W=[(raw,b,A)]
    for world in range(1,4):
        R=[r.copy()for r in rows];B=[list(a)for a in A]
        for z,col in enumerate(groups):
            perm=sorted(range(N),key=lambda r:hashlib.sha256(b'squall-field-shuffle-v1'+g.encode()+world.to_bytes(4,'big')+z.to_bytes(4,'big')+r.to_bytes(4,'big')).digest())
            for r,s in enumerate(perm):
                R[r+1][z]=rows[s+1][z]
                for k in col:B[r][k]=A[s][k]
        # Preserve LF raw table format, which is the predictor's natural table law.
        rt=b'\n'.join(b'\t'.join(r)for r in R)+(b'\n'if raw.endswith(b'\n')else b'')
        db=connect(b);db.execute('delete from w')
        db.executemany('insert into w ('+','.join(map(quote,cols))+') values ('+','.join('?'for _ in cols)+')',B);db.commit()
        assert db.execute('select * from w order by id').fetchall()==[tuple(a)for a in B]
        W.append((rt,db.serialize(),B))
    return meta,(J,cols,rows,W)

def objects(raw):
    # Only frame top-level objects and their public ID field. Never parse
    # disallowed object contents into annotation structures.
    depth=0;st=None;inside=False;esc=False
    for i,c in enumerate(raw):
        if inside:
            if esc:esc=False
            elif c==92:esc=True
            elif c==34:inside=False
        elif c==34:inside=True
        elif c in (123,91):
            if c==123 and depth==1:st=i
            depth+=1
        elif c in (125,93):
            depth-=1
            if depth==1 and c==125:
                assert st is not None
                yield raw[st:i+1];st=None
    assert depth==0 and not inside
ID=re.compile(rb'"nt"\s*:\s*"([A-Za-z0-9_-]+)"')
def get_annotations(D):
    raw=get('data/squall.json');assert len(raw)==48997016 and blob(raw)=='e85b5b9af233c8087cbae3d2d76ccc9e8ce9ce81'
    A={};n=0
    for block in objects(raw):
        m=ID.findall(block);assert len(m)==1
        i=m[0].decode();n+=1
        if i not in D:continue
        a=json.loads(block);assert a['nt']==i and i not in A
        A[i]=a
    return A,dict(annotation_source_sha=H(raw),annotation_objects=n,panel_annotations=len(A))
def render(u,raw,cols,A):
    if u is None:return None
    if isinstance(u,(int,float)):
        if isinstance(u,float):
            if not math.isfinite(u):return None
            s=str(int(u))if u.is_integer()else str(u)
        else:s=str(u)
        return escape(s)
    if not isinstance(u,str):return None
    rows=[x.split(b'\t')for x in raw.splitlines()][1:]
    aliases=set()
    for r,a in zip(rows,A):
        for z,x in enumerate(r):
            v=a[cols.index('c'+str(z+1))]
            if isinstance(v,str)and v==u:aliases.add(x)
    if len(aliases)>1:return None
    return next(iter(aliases))if aliases else escape(u)
def execute(sql,world,cols):
    raw,b,A=world;db=connect(b);db.set_authorizer(auth)
    # One SELECT-only scalar, exact deterministic rerun; progress limit protects
    # malformed/untrusted reference query from unbounded work.
    calls=[0]
    def progress():calls[0]+=1;return int(calls[0]>1000)
    db.set_progress_handler(progress,1000)
    try:
        c=db.execute(sql)
        if len(c.description)!=1:return None,'multicolumn'
        r=c.fetchmany(2)
        if len(r)!=1:return None,'nonscalar'
        v=r[0][0]
        c=db.execute(sql);q=c.fetchmany(2)
        if q!=r:return None,'nondeterministic'
        a=render(v,raw,cols,A)
        if a is None:return None,'null_or_ambiguous_render'
        return a,None
    except sqlite3.Error:return None,'sql_execution'

def safe_table_load(item):
    try:return table_load(item)
    except (ValueError,AssertionError,KeyError,sqlite3.Error,UnicodeError)as e:
        p,g=item;return dict(path=p,group=g,exclude='data_or_resource_'+type(e).__name__),None

def main(jsdir,out):
    from collections import Counter
    import base64
    start=time.perf_counter();P,D,meta=chosen();print('SPLIT',meta,flush=True);meta.update(archive());print('ARCHIVE',meta['archive_compressed_bytes'],meta['archive_sha'],flush=True)
    tables={};T=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as ex:
        for m,a in ex.map(safe_table_load,sorted(P.items())):
            T.append(m)
            if a is not None:tables[m['path']]=a
    print('STRUCTURE',dict(Counter(a.get('exclude','OK')for a in T)),flush=True)
    if not tables:
        result=dict(meta=meta,tables=T,scope='no aligned typed table; annotation unopened')
        Path(out).write_text(json.dumps(result,indent=2));return
    ann,am=get_annotations(D);print('ANNOTATIONS',am,flush=True)
    reasons=Counter();requests=[];good={}
    for i,(q,p,y,g)in D.items():
        if p not in tables:reasons['table_excluded']+=1;continue
        if i not in ann:reasons['no_squall_annotation']+=1;continue
        a=ann[i];J,cols,rows,W=tables[p]
        if a['tbl']!=tid(p):reasons['annotation_table_id']+=1;continue
        ac=a['columns']
        if len(ac)==len(rows[0])+2 and [norm(str(z[0]))for z in ac[:2]]==['id','agg']:ac=ac[2:]
        if len(ac)!=len(rows[0]) or any(norm(str(z[0]))!=norm(unescape(x))for z,x in zip(ac,rows[0])):
            reasons['annotation_header_alignment']+=1;continue
        if b'|' in y:reasons['multitarget_factual']+=1;continue
        sql=' '.join(x[1]for x in a['sql']);requests.append(dict(id=i,sql=sql,is_list=J['is_list']));good[i]=(q,p,y,g)
    # Exact original parser/compiler in isolated process, no server/dependencies.
    proc=subprocess.run(['node',str(Path(jsdir)/'compile.js')],input=json.dumps(requests),text=True,capture_output=True,timeout=90,check=True)
    compiled=json.loads(proc.stdout);assert set(compiled)==set(good)
    worlds=[];C=Counter()
    for i,(q,p,y,g)in good.items():
        sql=compiled[i]
        if sql is None:reasons['official_compile']+=1;continue
        J,cols,rows,W=tables[p];a,err=execute(sql,W[0],cols)
        if err:reasons['factual_'+err]+=1;continue
        if a!=y:reasons['factual_raw_mismatch']+=1;continue
        ys=[a];why=None
        for w in W[1:]:
            z,e=execute(sql,w,cols)
            if e:why=e;break
            ys.append(z)
        if why:reasons['intervention_'+why]+=1;continue
        C['eligible_questions']+=1;C['all_worlds']+=len(W);C['answer_changes']+=sum(z!=y for z in ys[1:]);C['questions_any_change']+=int(any(z!=y for z in ys[1:]))
        C['distinct_world_input']+=len(set(w[0]for w in W))
        worlds.append(dict(group=g,question=base64.b64encode(q).decode(),worlds=[dict(table=base64.b64encode(w[0]).decode(),answer=base64.b64encode(z).decode())for w,z in zip(W,ys)]))
    assert C['eligible_questions']+sum(reasons.values())==len(D)
    result=dict(meta=meta,tables=T,annotations=am,excluded=dict(reasons),counts=dict(C),seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='FIT-only predeclared original content groups; program-generated reference scalar labels; no SQL/annotations emitted')
    Path(out).write_text(json.dumps(result,indent=2));Path(out+'.fit.json').write_text(json.dumps(worlds,separators=(',',':')))
    print(json.dumps({k:v for k,v in result.items()if k!='tables'},indent=2),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
