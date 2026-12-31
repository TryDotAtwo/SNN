"""FIT-only raw field structural screen; no Unicode semantics."""
import json,base64,hashlib,itertools,collections
PATH='unicode17_normalization_fit.json'
FIT='c2c5d66b9baa5bb1981a8e79e51c24529c05610972b722737ba2b3f23595e476'
def read():
 D=[base64.b64decode(x) for x in json.load(open(PATH))['docs_base64']];h=hashlib.sha256();A=[];R=[]
 for d in D:
  h.update(len(d).to_bytes(8,'little'));h.update(d);f=d.split(b';')
  assert len(f)>=6
  A.append(tuple(tuple(x.split()) for x in f[:5]));R.append(tuple(f[:5]))
 assert len(D)==15952 and sum(map(len,D))==2241802 and h.hexdigest()==FIT
 return D,A,R
def screen():
 D,A,R=read();res={'fit_digest':FIT,'rows':len(D),'bytes':sum(map(len,D)),'roles':[],'format':[],'shared':[]}
 for i in range(5):
  X=[a[i] for a in A];sy=set(itertools.chain.from_iterable(X));sing={v[0] for v in X if len(v)==1};multi=[v for v in X if len(v)>1]
  res['format'].append(dict(field=i,lengths=dict(collections.Counter(map(len,X))),distinct=len(set(X)),symbols=len(sy),singleton_symbols=len(sing),multi_rows=len(multi),
    multi_all_symbols_seen_singleton=sum(all(s in sing for s in x) for x in multi),multi_any_symbols_seen_singleton=sum(any(s in sing for s in x) for x in multi)))
 M={}
 for i,j in itertools.combinations(range(5),2):
  rows=[(a[i],a[j]) for a in A];G=collections.defaultdict(collections.Counter)
  for x,y in rows:G[x][y]+=1
  singles=collections.defaultdict(collections.Counter)
  for x,y in rows:
   if len(x)==1:singles[x[0]][y]+=1
  m={x:min(Y,key=lambda y:(-Y[y],y)) for x,Y in singles.items()};M[i,j]=m
  mul=[(x,y) for x,y in rows if len(x)>1]
  res['roles'].append(dict(source=i,target=j,token_copy=sum(x==y for x,y in rows),raw_copy=sum(a[i]==a[j] for a in R),
   distinct_sources=len(G),tuple_conflict=sum(sum(c.values())-max(c.values()) for c in G.values()),
   variable_len=sum(len(x)!=len(y) for x,y in rows),singleton_nonidentity=sum(len(x)==1 and x!=y for x,y in rows),
   repeated_expansion_outputs=sum(1 for y,n in collections.Counter(m.values()).items() if n>1),multi_rows=len(mul),
   multi_single_token_map_coverage=sum(all(s in m for s in x) for x,y in mul),
   multi_map_hits=sum(tuple(itertools.chain.from_iterable(m.get(s,(s,)) for s in x))==y for x,y in mul),
   multi_map_noncopy_hits=sum(x!=y and tuple(itertools.chain.from_iterable(m.get(s,(s,)) for s in x))==y for x,y in mul)))
 for a,b in itertools.combinations(M,2):
  A0=M[a];B0=M[b];keys=set(A0)&set(B0)
  shared=[x for x in keys if A0[x]==B0[x] and A0[x]!=(x,)]
  conflict=sum(A0[x]!=B0[x] for x in keys)
  same=sum(A0[x]==B0[x] for x in keys)
  res['shared'].append(dict(a=a,b=b,common_single_input_symbols=len(keys),matching=same,conflicting=conflict,
    shared_nonidentity_rules=len(shared),naive_duplicate_bytes=sum(len(x)+sum(map(len,A0[x])) for x in shared)))
 res['shared'].sort(key=lambda x:-x['naive_duplicate_bytes'])
 return res
if __name__=='__main__':print(json.dumps(screen()))
