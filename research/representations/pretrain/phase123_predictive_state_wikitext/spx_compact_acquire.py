"""Source-only compact SPX acquisition entry. Invoke only after actual
deterministic learner comparison; no raw data or parser here.
"""
from stochastic_pst import Model,Refused
from reciprocal_scaled import Refused as ScaledRefused
from spx_compact_source import CompactSource,Memory,Reuse,headroom
from spx_packed_rolling import Engine,exact_scorer
from spx_row_acquisition import acquire,DeterministicBound

def acquire_compact(tape,old,bits,work,*,max_wire,max_ticket_bits,limb,scaled_error,max_extra_bytes,deterministic_upper=None,allow_matched_only=False,domains=None,reuse=None):
 M=Model.wrap(old)
 if M.K<2:return None,None,dict(status="one-state domain: no mixed shared transition row possible; no source scan")
 if deterministic_upper is None and not allow_matched_only:
  return None,None,dict(status="deterministic class comparison not established; no stochastic source probe")
 B=Memory(max_extra_bytes);S=None;stat=[];before=headroom()
 try:
  S=CompactSource(tape,M,bits,work,B,reuse)
  if deterministic_upper is not None:deterministic_upper.bind(S)
  def factory(D,p,W):
   E=Engine(D,p,W);E.on_close=lambda t:stat.append((D.keys,t));return E
  r,w,T=acquire(tape,M,bits,work,max_wire=max_wire,max_ticket_bits=max_ticket_bits,limb=limb,scaled_error=scaled_error,deterministic_upper=deterministic_upper,domains=domains,source=S,engine_factory=factory,exact_scorer=exact_scorer(limb,B),compact_results=True)
  T.update(status="actual compact finite offers",named_extra_peak_bytes=B.peak,extra_byte_cap=B.cap,physical_buffers=B.allocs,as_headroom_before=before,as_headroom_after=headroom(),source_row_keys=len(S.index),rolling=stat,postings_reused=S.postings is not None,trace_reused=S.trace is not None,ceiling_reused=S.ceiling is not None,deterministic_scope=None if deterministic_upper is None else deterministic_upper.scope)
  return r,w,T
 except (Refused,ScaledRefused,MemoryError) as e:
  return None,None,dict(status="resource refusal; no stochastic CP selected",reason=str(e),named_extra_peak_bytes=B.peak,extra_byte_cap=B.cap,as_headroom_before=before,as_headroom_after=headroom(),rolling=stat,remaining_upper=None)
 finally:
  if S is not None:S.close()

