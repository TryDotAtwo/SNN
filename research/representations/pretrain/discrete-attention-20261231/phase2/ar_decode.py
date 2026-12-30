"""Exact batch-one raw autoregressive decode from the fitted joint CLUTRR checkpoint.
No torch, C++ or GPU. This reference uses the architecture's unchanged RawRelations Python module."""
import bisect,hashlib,json,math,random,sys,time
from collections import Counter
from itertools import accumulate
import clutrr_driver as d
from raw_relations import RawRelations

class Base:
    def __init__(self,bg,dense):
        self.order=bg['order'];self.dense=dense;self.rows={}
        for key,raw in sorted(bg['base'].items(),key=lambda t:(len(t[0]),t[0])):
            h=bytes.fromhex(key);c={int(x):n for x,n in raw.items()};n=sum(c.values())
            if not h: den=2*n+256;d0=1;u=0;parent=None
            else:
                parent=self.context(h[1:]);d0=self.rows[parent][0];u=len(c);den=(n+u)*d0
            if dense:
                if not h: ns=[2*c.get(x,0)+1 for x in range(256)]
                else:
                    parent_ns=self.rows[parent][2]
                    ns=[c.get(x,0)*d0+u*z for x,z in enumerate(parent_ns)]
                top=max(range(256),key=ns.__getitem__);cum=tuple(accumulate(ns))
                assert cum[-1]==den
                self.rows[h]=(den,top,tuple(ns),cum)
            else:
                keys=tuple(sorted(c));cum=tuple(accumulate(c[x] for x in keys))
                # Assign a placeholder top until this row is fully constructed.
                self.rows[h]=(den,0,c,keys,cum,parent,d0,u)
                candidates=set(c)|({self.rows[parent][1]} if h else {0})
                top=min(candidates,key=lambda x:(-self.num(h,x),x))
                self.rows[h]=(den,top,c,keys,cum,parent,d0,u)
    def context(self,tail):
        tail=(tail[-self.order:] if self.order else b'')
        while tail not in self.rows:tail=tail[1:]
        return tail
    def num(self,h,x):
        row=self.rows[h]
        if self.dense:return row[2][x]
        if not h:return 2*row[2].get(x,0)+1
        return row[2].get(x,0)*row[6]+row[7]*self.num(row[5],x)
    def cumul(self,h,x):
        row=self.rows[h]
        if self.dense:return row[3][x]
        i=bisect.bisect_right(row[3],x)
        upto=0 if not i else row[4][i-1]
        if not h:return 2*upto+x+1
        return upto*row[6]+row[7]*self.cumul(row[5],x)
def heap_bytes(value):
    seen=set()
    def rec(v):
        if id(v) in seen:return 0
        seen.add(id(v));n=sys.getsizeof(v)
        if isinstance(v,dict):n+=sum(rec(k)+rec(x) for k,x in v.items())
        elif isinstance(v,(tuple,list)):n+=sum(rec(x) for x in v)
        return n
    return rec(value)
def emit(base,h,c,cp,method,rng):
    row=base.rows[h];den=row[0];top=row[1];k=cp['weight'] if c is not None else 0;D=cp['denominator'];assert 0<=k<D
    if method=='greedy':
        if not k or c==top:return top
        ca=(D-k)*base.num(h,c)+k*den;ro=(D-k)*base.num(h,top)
        return c if ca>ro or (ca==ro and c<top) else top
    v=rng.randrange(den*D);lo=0;hi=255
    while lo<hi:
        mid=(lo+hi)//2
        upto=(D-k)*base.cumul(h,mid)+(k*den if k and c<=mid else 0)
        if v<upto:hi=mid
        else:lo=mid+1
    return lo
def job(bg,head,docs,N,method):
    pre=gen=0;elig=nonbase=0;digest=hashlib.sha256();lengths=Counter();live_max=0
    for i,p in enumerate(docs):
        rng=random.Random(int.from_bytes(hashlib.sha256(b'fixed-instance-v1:'+str(i).encode()).digest(),'big'))
        t=time.perf_counter();K=RawRelations(head['op']);state=K.initial();z=zz=256
        for x in p:
            state=K.transitions(state,x,(z,zz))[0][0];zz,z=z,x
        tail=p[-bg.order:] if bg.order else b''
        pre+=time.perf_counter()-t;t=time.perf_counter();out=bytearray()
        for j in range(N):
            c=K.emission_byte(state);h=bg.context(tail);x=emit(bg,h,c,head,method,rng)
            elig+=int(c is not None);nonbase+=int(x!=bg.rows[h][1])
            state=K.transitions(state,x,(z,zz))[0][0];zz,z=z,x
            tail=(tail+bytes([x]))[-bg.order:] if bg.order else b'';out.append(x)
        gen+=time.perf_counter()-t
        digest.update(len(out).to_bytes(8,'big')+out);lengths[len(set(out))]+=1
        live_max=max(live_max,len(K.B.node))
    return dict(prompts=len(docs),prefill_bytes=sum(map(len,docs)),new_raw_bytes=N*len(docs),
        prefill_s=pre,decode_s=gen,new_bytes_per_decode_s=N*len(docs)/gen,
        new_bytes_per_prefill_plus_decode_s=N*len(docs)/(gen+pre),eligible_emissions=elig,
        generated_byte_different_from_local_mode=nonbase,generated_doc_distinct_byte_count_hist=dict(lengths),
        peak_bank_nodes_of_any_prompt=live_max,generated_digest=digest.hexdigest())
def main():
    st=time.perf_counter();cpu=time.process_time();raw=open(sys.argv[1],'rb').read()
    assert hashlib.sha256(raw).hexdigest()=='2909b11cf4c6096ee4c389f5fdf2410491b1def0217c4314082df15b6dd5e877'
    joint=json.loads(raw);head=joint['memory'];a,data=d.get('train');docs=[p for p,y in a];common=time.perf_counter()-st
    engines={};full={};comp={}
    for name,dense in [('dense',True),('sparse',False)]:
        t=time.perf_counter();bg=Base(joint['background'],dense);comp[name]=time.perf_counter()-t;engines[name]=bg
        full[name]=dict(compiled_table_python_heap_bytes=heap_bytes(bg.rows),contexts=len(bg.rows),
          greedy=job(bg,head,docs,64,'greedy'),seeded_exact_sample=job(bg,head,docs,64,'sample'))
    e,g=engines.values();assert set(e.rows)==set(g.rows)
    # Exhaustive exact verification, outside timed decode: all coordinates of ALL frozen
    # background rows and rank/CDF integers; stronger than agreement on sampled trajectories.
    t=time.perf_counter();ncheck=0
    reference=d.Head(dict(order=joint['background']['order'],base=joint['background']['base'],denominator=4))
    max_float_error=0.
    for h in e.rows:
        er,gr=e.rows[h],g.rows[h];assert er[:2]==gr[:2];den=er[0]
        for x in range(256):
            u=e.num(h,x);assert u==g.num(h,x) and e.cumul(h,x)==g.cumul(h,x)
            max_float_error=max(max_float_error,abs(u/den-reference.bg(h,x)));ncheck+=1
    for mode in ('greedy','seeded_exact_sample'):
        for key in ('generated_digest','eligible_emissions','generated_byte_different_from_local_mode','peak_bank_nodes_of_any_prompt'):
            assert full['dense'][mode][key]==full['sparse'][mode][key]
    print(json.dumps(dict(python=sys.version,cpu_openblas_threads='1',unit='raw generated byte; batch one, no teacher forcing',
        frozen_checkpoint_bytes=len(raw),common_read_decode_and_public_train_fetch_s=common,compiled_layout_seconds=comp,
        observations=full,exact_distinct_background_coordinates_checked=ncheck,max_abs_binary64_reference_probability_error=max_float_error,
        separate_audit_wall_seconds=time.perf_counter()-t,overall_wall_s=time.perf_counter()-st,overall_cpu_s=time.process_time()-cpu),indent=2))
if __name__=='__main__':main()
