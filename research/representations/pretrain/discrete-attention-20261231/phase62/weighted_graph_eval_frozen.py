"""Single frozen fresh-world official TEST of weighted/unweighted raw graph
models, plus input-derived deterministic nominal metamorphic control.
All model and source hashes verified before archive TEST access.
"""
from graphlog_raw_eval_frozen import serialize,symmetry,iso,Stats
from raw_graph_role_deploy import RawGraph
from weighted_raw_graph import WeightedRawGraph
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import hashlib,json,zipfile,sys,resource
def main(archive,manifest,out):
    t=perf_counter();F=json.load(open(manifest));assert hashlib.md5(Path(archive).read_bytes()).hexdigest()==F['archive_md5']
    for p,h in F['source_hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    M={};fees={}
    for k,d in F['models'].items():
        z=Path(d['path']).read_bytes();assert hashlib.sha256(z).hexdigest()==d['sha'] and len(z)==d['bytes']
        M[k]=(WeightedRawGraph if k=='weighted'else RawGraph)(z);fees[k]=len(z)
    B=M['unweighted'];M['flat']=B;fees['flat']=fees['unweighted'];M['OFF']=B;fees['OFF']=len(B.off)
    # Only here first access to new official test.
    member=F['test_member'];data=zipfile.ZipFile(archive).read(member);sha=hashlib.sha256(data).hexdigest();assert sha!=F['train_member_sha']
    rows=data.splitlines();cap=max(1,int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2//len(rows));A={v:{k:defaultdict(Stats)for k in M}for v in ('original','renamed_reversed')};counts=Counter();times=Counter()
    for line in rows:
        d=json.loads(line);q0=d['query'];e=d['edges'];r=q0[:2];y=json.dumps(q0[2],ensure_ascii=True,separators=(',',':')).encode()
        a,b=symmetry(e,r);L={}
        for v,ed,qr in [('original',e,r),('renamed_reversed',a,b)]:
            s,q=serialize(ed,qr);counts[v+'_isomorphic']+=iso(B.role,ed,qr,s,q);Q={}
            for k,G in M.items():
                st=perf_counter()
                if k=='weighted':p,meta=G.law(s,q)
                elif k=='OFF':p,meta=None,{'route':'OFF'}
                elif k=='flat':p,meta=G.law(s,q,'flat',cap)
                else:p,meta=G.law(s,q,cap=cap)
                times[v+'_'+k]+=perf_counter()-st;Q[k]=(p,meta)
            depth=Q['unweighted'][1]['depth'];counts[v+'_depth_'+str(depth)]+=1
            for k,G in M.items():
                p,meta=Q[k]
                for g in ('all','depth_'+str(depth)):A[v][k][g].add(G,p,y,meta['route'])
            L[v]={k:p for k,(p,m) in Q.items()}
        for k in M:counts[k+'_exact_symmetry']+=L['original'][k]==L['renamed_reversed'][k]
    R={v:{k:{g:x.report(fees[k])for g,x in z.items()}for k,z in Q.items()}for v,Q in A.items()}
    O=dict(scope='single frozen new GraphLog test, weighted and unweighted common role; full raw reserve and paid model',test_member=member,test_sha=sha,rows=len(rows),counts=dict(counts),models=F['models'],aggregate=R,times=dict(times),seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out).write_text(json.dumps(O,indent=2));print(json.dumps({k:v['all']for k,v in R['original'].items()}));print(json.dumps({'counts':dict(counts),'seconds':O['seconds']}))
if __name__=='__main__':main(*sys.argv[1:])
