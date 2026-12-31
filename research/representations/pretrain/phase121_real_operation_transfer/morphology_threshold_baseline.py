"""Standalone same-input conventional PCS-I-like edit-tree threshold
baseline. Actual exact EDT1/portable MOR1, fixed published 5% threshold,
only supplied training names and unlabelled source token types during
fit. No all-use candidate verify before threshold, no gold/target input.
Not the full legacy context/slot/neural SIGMORPHON20 pipeline.
"""
from collections import Counter
from itertools import chain
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import argparse,json,resource
from edit_tree_candidates import Miner,Tree,extract
from reward_transducer_search import Meter,Refuse,uv,blob,Reader

class CombinedMeter(Meter):
 """Conservative combined named count ledger + largest transient pair
 scratch so far. Names use actual encoded wire bytes plus record counts;
 not a hard limit on Python objects, arbitrary limbs or OS RSS."""
 def __init__(self,work,records,seconds=None):
  super().__init__(work,records,seconds);self.extra=0;self.local_peak=0;self.transient=0
 def charge(self,n=1,records=0):
  q=max(records,self.local_peak)
  super().charge(n,q+self.extra+self.transient);self.local_peak=q
 def admit(self,new):
  old=self.extra;self.extra=new
  try:self.charge(0)
  except BaseException:self.extra=old;raise

def field_size(w):return len(uv(len(w)))+len(w)
def row_price(w,n):return 1+field_size(w)+len(uv(n))
def bank_size(A):return 0 if not A else 4+len(uv(len(A)))+sum(field_size(w)+2 for w in A)
def tree_bound(x,y):
 # Each internal LCS split consumes at least one distinct symbol of
 # both inputs. <=min lengths internal nodes, <=internal+1 leaves.
 # Sum literal payload bytes over leaves <= actual input+output bytes.
 n=min(len(x),len(y));a,b=len(x.encode()),len(y.encode());h=len(uv(max(len(x),len(y),a,b)))
 # named per-tree wire + a conservative recursive record/DP payload.
 return 4+n*(1+2*h)+(n+1)*(1+2*h)+(n+2)*(a+b)+3*(len(y)+1)+2*(n+1)
def mor_wire(wires):
 # Same actual portable canonical MOR1 wire, fixed rate1 because this
 # baseline predicts sets only, not a probabilistically fitted raw law.
 A=tuple(sorted(set(wires)))
 return b''if not A else b'MOR1'+uv(len(A))+b''.join(blob(w)+uv(1)+uv(1)for w in A)
def read_mor(cp):
 if not cp:return ()
 R=Reader(cp)
 if R.raw(4)!=b'MOR1':raise ValueError("MOR1 tree bank")
 n=R.uint();A=[]
 for _ in range(n):
  w=R.word();T=Tree.read(w)
  if R.uint()!=1 or R.uint()!=1:raise ValueError("fixed threshold bank unit rate")
  A.append(T)
 if R.i!=len(cp)or mor_wire(t.wire()for t in A)!=cp:raise ValueError("canonical threshold bank")
 return tuple(A)
def forms(A,x):
 x=bytes(x);return tuple(sorted({x}|{w for t in A if (w:=t.output(x))}))
def threshold_count(tokens,lemmas,work,records,seconds,template_cap=None,bank_cap=None):
 T0=perf_counter();tokens=tuple(tokens);L=tuple(lemmas)
 if not tokens or not L or any(type(x)is not bytes or not x for x in chain(tokens,L))or len(set(L))!=len(L):raise ValueError("nonempty normalized source and unique names")
 if template_cap is not None and template_cap<0 or bank_cap is not None and bank_cap<0:raise ValueError("physical code cap")
 D=Counter(tokens);W=tuple(sorted(D));M=Miner(L,W,tuple(D[w]for w in W),0 if template_cap is None else template_cap,work,records,max(0,seconds-(perf_counter()-T0)) if seconds is not None else None)
 C=CombinedMeter(work,records,max(0,seconds-(perf_counter()-T0)) if seconds is not None else None);M.C=C
 H={};seen=set();payload=0;pairs=omitted=committed=0;complete=False;reason="not started"
 # Root input bytes and source vocabulary/lemma objects are separately
 # resident; current named combined cap counts actual packed frequency
 # ledger and the ordinary Miner transient named records. RSS measured.
 prep=perf_counter()-T0
 try:
  for i,j in M.pairs():
   C.charge();pairs+=1
   if i not in seen:
    C.admit(payload+len(seen)+1);seen.add(i)
   C.transient=tree_bound(M.L[i],M.W[j]);C.charge(0)
   z=extract(M.L[i],M.W[j],C).wire();C.charge(len(z))
   C.transient=len(z)
   if template_cap is not None and len(z)>template_cap:omitted+=1;C.transient=0;continue
   old=H.get(z,0);n=old+1
   if n>len(L):raise RuntimeError("deterministic edit tree counted twice per lemma")
   new=payload+row_price(z,n)-(row_price(z,old)if old else 0)
   C.admit(new+len(seen));H[z]=n;payload=new;committed+=1;C.transient=0
  C.charge(0)
  complete=True;reason="complete exact distinct plausible-pair extraction"
 except Refuse as e:reason=str(e)+"; extraction incomplete"
 C.transient=0
 t1=perf_counter()
 # On incomplete extraction, count thresholds use FULL inventory as
 # a conservative upper bound on final effective lemma weight. Every
 # retained tree is proved included in complete declared threshold
 # menu, but omitted candidates are unresolved, not negative.
 effective=len(seen)if complete else len(L)
 tau=max(2,(effective+19)//20);identity=Tree(2).wire();implicit=False
 cp=b'';required=None;bank_complete=False;bank_refused=False;selection_complete=False;selected_rules=encoded_rules=0
 try:
  # First count physical selected bank without allocating its sorted
  # wire list. This pass and actual replay share the same remaining cap.
  n=body=0
  for w,k in H.items():
   C.charge()
   if k<tau:continue
   selected_rules+=1
   if w==identity:implicit=True;continue
   n+=1;body+=field_size(w)+2
  required=0 if not n else 4+len(uv(n))+body;selection_complete=True
  if bank_cap is not None and required>bank_cap:
   bank_refused=True;reason+="; full threshold bank exceeds physical code cap"
  else:
   C.admit(payload+len(seen)+2*required+2*n)
   C.charge(len(H))
   B=tuple(sorted(w for w,k in H.items()if k>=tau and w!=identity))
   cp=mor_wire(B)
   if len(B)!=n or len(cp)!=required:raise RuntimeError("physical bank size")
   Q=read_mor(cp)
   if len(Q)!=n or mor_wire(t.wire()for t in Q)!=cp:raise RuntimeError("actual portable bank replay")
   C.charge(0);encoded_rules=n;bank_complete=complete
 except Refuse as e:
  cp=b'';bank_refused=True;bank_complete=False;reason+="; bank admission/selection refused: "+str(e)
 z=dict(scope="same supplied training names + raw source vocabulary; PCS-I-like exact EDT1 frequency threshold, fixed external 5 percent, set-valued identity default; no gold or full legacy neural stage",
        extraction_complete=complete,complete=bank_complete,reason=reason,bank_refused=bank_refused,
        source_tokens=len(tokens),source_types=len(W),train_lemmas=len(L),actual_seen_lemmas=len(seen),
        threshold_effective_lemmas=effective,threshold=tau,conservative_partial_threshold=not complete,
        plausible_pairs_seen=pairs,counted_pairs=committed,template_cap=template_cap,physically_excluded_pairs=omitted,
        distinct_counted_trees=len(H),threshold_selected_rules=selected_rules if selection_complete else None,partial_selection_seen=selected_rules,selection_complete=selection_complete,identity_implicit=implicit if selection_complete else None,
        encoded_rules=encoded_rules,cp_bytes=len(cp),required_threshold_bank_bytes=required,
        bank_cap=bank_cap,cp_sha=sha256(cp).hexdigest(),actual_count_ledger_named=payload,peak_named=C.peak,
        work=C.work,work_cap=work,record_cap=records,pair_stats=dict(M.stats),complete_preparation_s=prep,
        count_s=t1-T0,count_excluding_preparation_s=t1-T0-prep,selection_s=perf_counter()-t1,elapsed_s=perf_counter()-T0,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return cp,z
def fit(a):
 start=perf_counter();raw=Path(a.tokens).read_bytes();names=Path(a.train_lemmas).read_bytes()
 T=raw.splitlines();L=names.splitlines()
 cp,z=threshold_count(T,L,a.work,a.records,max(0,a.seconds-(perf_counter()-start)),a.template_cap,a.bank_cap)
 # Actual caller writes only this fixed source bank+aggregates. No raw
 # or source form names in telemetry/output JSON.
 Path(a.out+".bin").write_bytes(cp)
 z.update(raw_source_bytes=len(raw),source_name_bytes=len(names),source_sha=sha256(raw).hexdigest(),lemma_sha=sha256(names).hexdigest(),whole_elapsed_s=perf_counter()-start)
 Path(a.out+".json").write_text(json.dumps(z,indent=2))
 return z
def predict(a):
 start=perf_counter();cp=Path(a.cp).read_bytes();A=read_mor(cp);L=Path(a.lemmas).read_bytes().splitlines();setup_s=perf_counter()-start
 # Same public evaluator ABI, heldout names only AFTER threshold bank
 # freeze. Actual forms all unique nonempty plus lemma identity, no repair.
 with open(a.out,"w",encoding="utf-8")as f:
  for x in L:
   f.write(json.dumps(dict(lemma=x.decode("utf-8"),forms=[w.decode("utf-8")for w in forms(A,x)]),ensure_ascii=False)+"\n")
 return dict(scope="fixed threshold bank external set-only prediction",names=len(L),operations=len(A),cp_bytes=len(cp),setup_s=setup_s,elapsed_s=perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main():
 p=argparse.ArgumentParser();S=p.add_subparsers(dest="cmd",required=True);a=S.add_parser("fit")
 a.add_argument("--tokens",required=True);a.add_argument("--train-lemmas",required=True);a.add_argument("--out",required=True)
 a.add_argument("--seconds",required=True,type=float);a.add_argument("--work",required=True,type=int);a.add_argument("--records",required=True,type=int)
 a.add_argument("--template-cap",type=int);a.add_argument("--bank-cap",type=int)
 a=S.add_parser("predict");a.add_argument("--cp",required=True);a.add_argument("--lemmas",required=True);a.add_argument("--out",required=True)
 a=p.parse_args()
 if a.cmd=="fit" and a.seconds<0:raise ValueError("nonnegative source seconds")
 print(json.dumps(fit(a)if a.cmd=="fit"else predict(a)),flush=True)
if __name__=="__main__":main()
