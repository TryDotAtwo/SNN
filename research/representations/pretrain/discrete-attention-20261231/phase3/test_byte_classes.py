import itertools,random,math,numpy as np,json
import byte_classes as a
rng=random.Random(8106);nc=npair=0;worst=0.
for B in range(1,7):
 for t in range(16):
    ds=[bytes(rng.randrange(B) for _ in range(12)) for j in range(4)];ws=[1,3,2,0.5]
    alpha,C=a.statistics(ds,ws);o=a.objective(C)
    d=a.deltas(C)
    for i,j in itertools.combinations(range(len(alpha)),2):
        exact=a.objective(a.merge_table(C,i,j))-o;dx=abs(d[i,j]-exact);worst=max(worst,dx);assert dx<4e-10;npair+=1
    old,nodes,m=a.byte_classes(ds,ws);perm=list(range(256));rng.shuffle(perm);ren=[bytes(perm[x] for x in doc) for doc in ds]
    fresh,nn,mm=a.byte_classes(ren,ws)
    assert [tuple(perm[k] for k in mask) for mask in nodes]==nn;nc+=1
print(json.dumps(dict(source_instances=nc,all_one_step_table_deltas=npair,bit_relabeling_retained=True,max_finite_float_error=worst)))