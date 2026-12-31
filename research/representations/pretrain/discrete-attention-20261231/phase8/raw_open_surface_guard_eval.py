"""One preregistered fresh n7/m4 surface-shift evaluation; same common real raw base/copy cache.
Report all starts/terminators, full code lengths and unrestricted maximum-likelihood decisions.
"""
import random,itertools,math,time,copy,collections
from raw_latent_scope_protocol import group
from raw_latent_scope import Kernel
from raw_open_surface_guard import Program
def transformed_groups(B=65400):
 n,m=7,4;gs=[];total=0
 for i in itertools.count():
  g=group('orthographic-transfer',i,n,m);r=random.Random('new-surface/%d'%i);alph=b'abcdefghijklmnopqrstuvwxyz'
  first=bytes([r.choice(alph)]);ss=[first+bytes(a) for a in itertools.product(alph,repeat=2)];r.shuffle(ss)
  def tr(x):
   b=bytearray();tok=bytearray()
   for c in x:
    if c in (10,32):
     if tok:b.extend(ss[int(bytes(tok),16)]);tok.clear()
     b.append(c)
    else:tok.append(c)
   if tok:b.extend(ss[int(bytes(tok),16)])
   return bytes(b)
  gg=[(tr(e.prefix),tr(e.answer),e.known_required) for e in g];inc=sum(len(h)+len(y) for h,y,k in gg)
  if total+inc>B:break
  total+=inc;gs.append(gg)
 return gs
def run(bg,ops,scope,tick):
 gs=transformed_groups();K=('open','global','operand','guard');N=0;B=0;ll=collections.Counter();counts=collections.Counter();known=collections.Counter();prob=collections.Counter();cells=collections.defaultdict(collections.Counter)
 maxreg=-math.inf;max_states=0;max_slots=0;totalwork=0;ts=time.perf_counter()
 for g in gs:
  for h,y,identified in g:
   P=Program(bg,ops,scope,tick);G=Kernel(ops,'global',2);L=collections.Counter();N+=1;B+=len(h)+len(y);cells[h][y]+=1;known['n']+=identified
   def step(p,k,b):
    z=p.observe(b);z['global']=k.observe(b,z['open']);return z
   for b in h:L.update(step(P,G,b))
   for k in K:
    p=copy.deepcopy(P,{id(bg):bg});gl=copy.deepcopy(G);out=bytearray()
    for _ in range(4): # fixed by preregistered three-byte surface plus one outer delimiter
     v=p.predict();vv=gl.vector(v['open']) if k=='global' else v[k];b=max(range(256),key=lambda j:vv[j]);out.append(b);step(p,gl,b)
     if b==p.Native.o:break
    correct=bytes(out)==y;counts[k]+=correct;known[k]+=identified and correct
   A=collections.Counter()
   for b in y:A.update(step(P,G,b))
   for k in K:prob[k]+=math.exp(A[k])
   L.update(A);ll.update(L);maxreg=max(maxreg,max(L['uniform'],L['open'],L['operand'])-L['guard']);max_states=max(max_states,P.Native.max_states);max_slots=max(max_slots,P.Native.peak_map_slots);totalwork+=P.Native.lookups
 return dict(docs=N,groups=len(gs),bytes=B,new_surface_bytes=3,finite_matched_ceiling=sum(max(v.values()) for v in cells.values()),num_exact_prefixes=len(cells),correct=dict(counts),known_correct=dict(known),mean_true_string_probability={k:p/N for k,p in prob.items()},bpb={k:-x/B/math.log(2) for k,x in ll.items()},worst_per_doc_regret_nats_against_best_guarded_source=maxreg,log3=math.log(3),max_assignments_hop_or_boundary=max_states,max_tracked_dict_slots=max_slots,ops_scoring=totalwork,wall_s=time.perf_counter()-ts)
