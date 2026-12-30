import os,time,base64,hashlib,json
import affix_edges as Af
import unmarked_writer as U
def job(ds,ev,aff,role):
    B=Af.baserows(ds);t=time.perf_counter();heads=U.scan(ds,B,aff,role)
    top={str(k):max((z for z in heads if z['keys']==k),key=lambda z:z['gain']) for k in range(3)}
    # Bytecode (normal mode/rank/gate) shared vocabulary, with dedicated 3-byte tag + 3 payload bytes, fixed off branch.
    out={'train_docs':len(ds),'test_docs':len(ev),'wall_s':time.perf_counter()-t,'conditional_wire_bytes':6,'train_by_filter_nkeys':top}
    if ev:out['test_by_nkeys']={k:U.apply(ev,B,aff,role,h)[0] for k,h in top.items()}
    return out
