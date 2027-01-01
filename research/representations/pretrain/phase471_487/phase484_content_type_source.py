"""Actual raw input-only content dictionary and contextual incidence.
No gold offsets or semantic annotation. Type-learning source uses
original 1000 contexts + original observed queries; all official
same-context alternates kept separate for prospective query controls.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase445_natural_segment_birth import segments
from causal_native_package import Reader
from collections import Counter,defaultdict
import pickle,json,time,resource
def main():
 t=time.monotonic();I=fields();p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint()
 C=Counter();Q=Counter();seq=[]
 for c,q,y in I:
  G=segments(c,d);W=tuple(c[a:b]for a,b in G);T=tuple(q.split(bytes((d,))))
  C.update(W);Q.update(T);seq.append((W,T,tuple(G)))
 voc=tuple(sorted(set(C)|set(Q)));ix={w:i for i,w in enumerate(voc)};bos=len(voc);eos=bos+1
 # Separate actual field and directional neighbor token identities.
 # Counts reflect observed input text, no answer or target event.
 incidence=defaultdict(Counter);pairs=Counter();N=Counter()
 for W,T,G in seq:
  for role,A in enumerate((W,T)):
   R=[bos,*[ix[w]for w in A],eos]
   for k,i in enumerate(R[1:-1],1):
    incidence[i][(role,0,R[k-1])]+=1;incidence[i][(role,1,R[k+1])]+=1
    N['input_tokens']+=1
   pairs.update((role,a,b)for a,b in zip(R,R[1:]))
 out=dict(vocabulary=voc,frequency=tuple((C[w],Q[w])for w in voc),context_rows=tuple(tuple(sorted(incidence[i].items()))for i in range(len(voc))),transitions=tuple(sorted(pairs.items())),frames=tuple((tuple(ix[w]for w in W),tuple(ix[w]for w in T),G)for W,T,G in seq),delimiter=d,bos=bos,eos=eos)
 Path('phase484_content_type_source.private.bin').write_bytes(pickle.dumps(out))
 R=dict(scope='actual input-only raw content vocabulary and typed directional context incidence, original 1000 TRAIN contexts/queries, no answer/offset/semantic labels; prospective grouped alternates not used',frames=len(I),context_fragment_events=sum(C.values()),query_fragment_events=sum(Q.values()),vocabulary=len(voc),context_vocab=len(C),query_vocab=len(Q),overlap_vocab=len(set(C)&set(Q)),singleton_types=sum(C[w]+Q[w]==1 for w in voc),context_incidence_cells=sum(len(v)for v in incidence.values()),unique_transition_cells=len(pairs),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase484_content_type_source.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
