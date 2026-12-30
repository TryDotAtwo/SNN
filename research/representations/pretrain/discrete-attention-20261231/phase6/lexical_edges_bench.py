import lexical_edges as E
import base64,json,itertools,time,sys
from collections import Counter
def brute(ds):
 r={}
 for xs in ds:
  for i in range(1,len(xs)-1):
   for j in range(i+1,len(xs)):
    p=tuple(v.hex() for v in xs[i:j]);r.setdefault(p,[]).append((xs[i-1],xs[j]))
 return {p:(int(all(x==y for x,y in rows)),len(rows)) for p,rows in r.items() if len({x for x,y in rows})>1 and len({y for x,y in rows})>1}
def test(raws):
 m,z=E.induce(raws,[32],only_positive=False);ds=[[w for _,w in E.closed(raw,[32])] for raw in raws]
 a={tuple(p):(tie,j[1]) for (p,tie),j in zip(m['patterns'],z['individual_stats'])}
 assert a==brute(ds),(a,brute(ds))
 for raw in raws:
  oracle=[];tok=list(E.closed(raw,[32]))
  for j,(t,right) in enumerate(tok):
   for id,(hexes,tie) in enumerate(m['patterns']):
    d=len(hexes);i=j-d-1
    if i>=0 and tuple(v.hex() for _,v in tok[i+1:j])==tuple(hexes) and (not tie or tok[i][1]==right):oracle.append((t,tok[i][1],id,right))
  assert sorted(oracle)==sorted(E.edges(m,raw)),(raw,oracle,list(E.edges(m,raw)))
small=0
for n in range(8):
 for tup in itertools.product((b'a',b'b'),repeat=n):
  raw=b' '.join(tup)+b' ';test([raw]);test([raw,b'a a b a c b a  b b c a ']);small+=2
print('SMALL',small,flush=True)
for corpus,fn in zip(('clutrr','factor'),sys.argv[1:]):
 ds=[base64.b64decode(d) for d in json.load(open(fn))['docs_base64']];t=time.perf_counter();m,z=E.induce(ds)
 edges=[list(E.edges(m,d)) for d in ds];counts=Counter(i for es in edges for _,_,i,_ in es);deg=Counter();mix=Counter()
 for es in edges:
  tags={}
  for _,x,i,y in es:
   if x!=y:tags.setdefault(x,set()).add(i);tags.setdefault(y,set()).add(i)
  for v in tags.values():deg[len(v)]+=1
  mix[len({i for t,x,i,y in es})]+=1
 di=dict(seconds=time.perf_counter()-t,model=m,unlabelled_training_bytes=sum(map(len,ds)),documents=len(ds),edges=sum(map(len,edges)),docs_with_edges=sum(map(bool,edges)),distinct_edge_types_used=len(counts),multiple_template_endpoint_doc_nodes=sum(n for d,n in deg.items() if d>=2),multiple_edge_type_docs=sum(n for c,n in mix.items() if c>=2),diag=z)
 print('RESULT '+corpus+' '+json.dumps(di,separators=(',',':')),flush=True)
