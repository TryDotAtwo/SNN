"""Reproduce unmarked and marked models from raw strings; optionally reproduce published
TRAIN-only factorial corpus. No evaluation split accessed or selected by this program.
Model export bytes include the base. Save/write paths are caller-provided, not used by training.
"""
import argparse,base64,gzip,hashlib,json,math
from collections import Counter,defaultdict
import raw_orbit_pointer as orb
import raw_marked_orbit as marked

def basecounts(docs,order=2):
    rows=defaultdict(Counter)
    for d in docs:
        c=[256]*order
        for x in d:
            for k in range(order+1):rows[','.join(map(str,c[-k:])) if k else ''][str(x)]+=1
            if order:c=(c+[x])[-order:]
    return {k:dict(v) for k,v in rows.items()}

def pack(envelope):
    raw=json.dumps(envelope,sort_keys=True,separators=(',',':')).encode()
    blob=gzip.compress(raw,mtime=0)
    return dict(sha256=hashlib.sha256(blob).hexdigest(),bytes=len(blob),blob=base64.b64encode(blob).decode())

def train(docs,D=4):
    if not docs:raise ValueError('empty corpus')
    base=basecounts(docs,2);M=orb.selectmask(docs);out={}
    for kind in ('layout','pattern'):
        word,stats=orb.fit(docs,base,2,M,kind,D=D,priced=True)
        a=pack({'format':'raw-orbit-open-name-checkpoint-v1','base':base,'module':word})
        marks,ms=marked.train(docs,word,base)
        b=pack({'abi':'marked-orbit-composite-v1','base':base,'module':word,'marker':marks})
        out[kind]={'plain':a,'marked':b,'word_train':stats,'marker_train':ms}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--docs-json');group.add_argument('--factorial-train',action='store_true')
    p.add_argument('--output',required=True);args=p.parse_args()
    if args.factorial_train:
        import factorbench as f
        docs=[e.raw for i in range(327) for e in f.group('train',i,2)]
    else:
        with open(args.docs_json) as fp:docs=[base64.b64decode(x) for x in json.load(fp)['docs_base64']]
    full=train(docs)
    with open(args.output,'w') as fp:json.dump(full,fp,separators=(',',':'))
    for k,v in full.items():
        print(k,v['plain']['bytes'],v['plain']['sha256'],v['marked']['bytes'],v['marked']['sha256'])
