"""Independent source partitioner: Unicode17 NormalizationTest conformance records.
The only downstream model data are exact raw FIT record bytes. Any field parsing
is provenance/split logic, not learner input or Unicode semantics. No reserve dump.
"""
import hashlib, json, re, base64, struct
from collections import defaultdict, Counter
from urllib.request import urlopen, Request

URL="https://www.unicode.org/Public/17.0.0/ucd/NormalizationTest.txt"
LICENSE="https://www.unicode.org/copyright.html"
SALT=b"unicode17-normalization-exact-field-v1\0"
FIELD=re.compile(rb"[0-9A-F]+(?: [0-9A-F]+)*\Z")

def h(x):return hashlib.sha256(x).hexdigest()
def digest(ds):
    z=hashlib.sha256()
    for d in ds:z.update(struct.pack("<Q",len(d)));z.update(d)
    return z.hexdigest()
def fetch():
    req=Request(URL,headers={"User-Agent":"research-validation/1.0"})
    with urlopen(req,timeout=60)as r:
        assert r.geturl()==URL and r.status==200
        return r.read()

def parse(raw):
    rows=[];part=b"none";meta=Counter();parts=Counter()
    for i,line in enumerate(raw.splitlines(keepends=True)):
        b=line.strip()
        if not b or b.startswith(b"#"):
            meta["blank_or_comment"]+=1;continue
        if b.startswith(b"@"):
            # A recorded group descriptor, not a model feature.
            part=b.split(b"#",1)[0].strip().split(None,1)[0]
            meta["directive"]+=1;continue
        v=b.split(b"#",1)[0].strip().split(b";")
        if v and not v[-1].strip():v.pop()
        f=tuple(b" ".join(x.split()).upper()for x in v)
        if len(f)!=5 or not all(FIELD.fullmatch(x)for x in f):
            # Do not quietly train on malformed or unrecognized data rows.
            raise ValueError(f"Unexpected source record at line {i+1}; stop before fitting")
        rows.append((i,part,line,f));parts[part.decode("ascii")]+=1
        meta["records"]+=1
    return rows,dict(meta),dict(parts)

def partition(raw):
    assert b"NormalizationTest-17.0.0.txt" in raw[:1024]
    rows,meta,parts=parse(raw)
    n=len(rows);P=list(range(n));owner={}
    def root(i):
        while P[i]!=i:P[i]=P[P[i]];i=P[i]
        return i
    def union(i,j):
        i=root(i);j=root(j)
        if i!=j:P[max(i,j)]=min(i,j)
    for i,(_,_,_,fs)in enumerate(rows):
        for f in fs:
            if f in owner:union(i,owner[f])
            else:owner[f]=i
    least={};sizes=Counter()
    for i,(_,_,_,fs)in enumerate(rows):
        r=root(i);sizes[r]+=1
        least[r]=min(least.get(r,min(fs)),min(fs))
    reserve={r for r,f in least.items()
             if int.from_bytes(hashlib.sha256(SALT+struct.pack("<I",len(f))+f).digest(),"big")%5==0}
    # Exact all-field component isolation; no gold correctness used.
    masks=[root(i) not in reserve for i in range(n)]
    seen={};counts={True:Counter(),False:Counter()}
    F=[];R=[]
    for i,(_,part,d,fs)in enumerate(rows):
        m=masks[i];counts[m][part.decode("ascii")]+=1
        for f in fs:assert seen.setdefault(f,m)==m
        (F if m else R).append(d)
    out=dict(source_url=URL,source_sha=h(raw),source_bytes=len(raw),license_url=LICENSE,
        source_metadata=meta,parts=parts,salt_hex=SALT.hex(),modulus=5,reserve_remainder=0,
        distinct_field_sequences=len(owner),components=len(least),largest_component=max(sizes.values()),
        fit_components=len(least)-len(reserve),reserve_components=len(reserve),
        fit=dict(records=len(F),bytes=sum(map(len,F)),sha_len8le=digest(F),part_counts=dict(counts[True])),
        reserve=dict(records=len(R),bytes=sum(map(len,R)),sha_len8le=digest(R),part_counts=dict(counts[False])),
        mask_sha=h(bytes(masks)),scope="one complete raw record per reset; five-field exact-sequence split; no semantic APIs")
    return F,out

def main(raw):
    F,meta=partition(raw)
    # No reserve records written or returned from public API.
    return meta,{"docs_base64":[base64.b64encode(d).decode("ascii")for d in F]}

if __name__=="__main__":
    # Run only after separate authorization for this initial source split.
    import sys
    raw=fetch();meta,fit=main(raw);meta["header_license_markers"]={k.decode():k in raw[:2048].lower() for k in (b"copyright",b"terms_of_use",b"license",b"unicode, inc.")}
    with open(sys.argv[1],"w")as f:json.dump(meta,f,indent=2)
    with open(sys.argv[2],"w")as f:json.dump(fit,f,separators=(",",":"))
    print(json.dumps(meta,indent=2))
