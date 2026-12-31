"""Unannotated source marker offers; no evaluator oracle or record boundaries.
All observed one-byte literals first; general marker index can extend this
finite menu. Source observational-law dedup, score exact after baseline.
"""
from mixed_frame_phase73_model import *
from time import perf_counter
from hashlib import sha256
import json

def module_cps():return tuple(strip_module(Path(p).read_bytes())for p in ('dm_math_phase69_selected.bin','dm_math_phase70_quotient.bin','clutrr_phase72_additive_rawselected.bin'))
def prefilter(M,c,app):
 if isinstance(M,NL):
  if app and (M.schema.O not in c[0] or M.schema.C not in c[0]):return False
 else:
  G=M.numeric.G if isinstance(M,Composition)else M.G
  if not any(x in c[0]for x in G.D):return False
 return True

def discover(raw,mods,base,markers,seconds,out):
 t=perf_counter();end=t+seconds;M=tuple(map(read_module,mods));L={};metrics=[];Scans=0;offers=0;zero=0;dedup=0;retained=0;native_calls=0;complete=True
 for marker in markers:
  if perf_counter()>=end:complete=False;break
  E=tuple(ends(raw,marker));cache={};mr=[];Scans+=1
  # Fixed literal marker; trimming either observed full marker or no trim.
  # Longer marker/trim lattice is separately offered by general index.
  for trim in sorted(set((0,len(marker)))):
   for mode in (0,1,2):
    for mi,v in enumerate(M):
     for app in ((1,2,0)if isinstance(v,NL)else(0,)):
      if perf_counter()>=end:complete=False;break
      A=[];matched=0;mass=F(0);nbytes=0
      for i,c in captures(raw,E,trim,mode,arity(v)):
       if i>=len(raw):continue
       if not prefilter(v,c,app):continue
       k=(mi,app,c)
       if k not in cache:cache[k]=native(v,c,app);native_calls+=1
       Q=cache[k]
       if Q is None:continue
       T=native_match(raw,i,Q);A.append((i,T));matched+=bool(T);mass+=sum(T.values());nbytes+=sum(j[0]for j in T)
      offers+=1
      if not matched:zero+=1;continue # no compatible semantic path mass cannot improve proper raw reserve
      rule=Rule(mi,marker,trim,mode,app);F0=build_frame(base,mods,(rule,));cp=F0.wire();ns=ns_wire(A);h=sha256(ns).hexdigest();old=L.get(h)
      r=dict(marker_hex=marker.hex(),trim=trim,mode=mode,module=mi,app=app,active=len(A),matched=matched,matched_mass=float(mass),matched_bytes=nbytes,bytes=len(cp),ns_sha=h)
      if old is not None:
       assert Path(old['nsl']).read_bytes()==ns;dedup+=1
       if (len(cp),cp)<(old['bytes'],Path(old['path']).read_bytes()):
        Path(old['path']).write_bytes(cp);r.update(id=old['id'],path=old['path'],nsl=old['nsl']);L[h]=r
      else:
       j=retained;retained+=1;p=f'{out}_{j}';Path(p+'.head').write_bytes(cp);Path(p+'.nsl').write_bytes(ns);r.update(id=j,path=p+'.head',nsl=p+'.nsl');L[h]=r
      mr.append((mi,app,matched,len(A)))
     if not complete:break
    if not complete:break
   if not complete:break
  if mr:metrics.append(dict(marker=marker.hex(),occurrences=len(E),nonzero=len(mr),max_matched=max(x[2]for x in mr)))
  if not complete:break
  # Cache lifetime only this marker, not an implicit persistent model.
 J=dict(scope='unannotated source, observed byte marker offers, source-equivalent actual native ledgers; no global boundary equivalence',markers_offered=len(markers),markers_started=Scans,offers=offers,zero_match_excluded=zero,same_law_reuses=dedup,retained=len(L),native_calls=native_calls,complete=complete,seconds=perf_counter()-t,metrics=metrics,candidates=sorted(L.values(),key=lambda x:(-x['matched_mass'],x['bytes'],x['id'])));Path(out+'_result.json').write_text(json.dumps(J,indent=2));print({k:v for k,v in J.items()if k not in ('metrics','candidates')},flush=True);return J
if __name__=='__main__':
 raw=Path('mixed_frame_phase73_fit.raw').read_bytes();mods=module_cps();B=Path('clutrr_phase72_raw_ppm_copy.bin').read_bytes();C=Counter(raw);markers=tuple(bytes([x])for x in sorted(C,key=lambda x:(-C[x],x)));seconds=83.846*len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;discover(raw,mods,B,markers,seconds,'mixed_frame_phase73_byte_rule')
