"""One actual TRAIN source field (shortest for exact Fraction reference)
from restored complete checkpoint; verify autoregressive product against
independent directed whole-field latent DP. Not a heldout benchmark.
"""
from recovered_online_role_reader import Online
from recovered_source_base import fields
from recovered_causal_role_grammar import extended
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
from recovered_ppm_reader import Reader as PPMReader
from pathlib import Path
import json,time,resource

def check(z,w):
 t=time.monotonic();P=Online.read(z);Q=Online.read(z);p=Q.P;h=p.M.h[0];X=[F(1)];old=F(1)
 for y in w:
  v=p.observe(y);old*=v;X.append(X[-1]*(1-h)/v)
 old*=p.probability(256);A=Q.M.matches(w);E=Q.B.prepare(w,0)[1]
 # actual precision derived from prior directed field-arithmetic envelope.
 prec=(sum(map(len,[w]))*128).bit_length()+16
 with localcontext() as c:
  c.prec=prec;c.rounding=ROUND_FLOOR;PL=[D(v.numerator)/D(v.denominator)for v in X]
 with localcontext() as c:
  c.prec=prec;c.rounding=ROUND_CEILING;PU=[D(v.numerator)/D(v.denominator)for v in X]
 l=F(extended(Q.M,w,0,A,PL,PU,prec,True,Q.ro,E));u=F(extended(Q.M,w,0,A,PL,PU,prec,False,Q.ro,E));length=F(1,1)/((1-h)**len(w)*h);lo=old*(1-Q.lam+Q.lam*l*length);hi=old*(1-Q.lam+Q.lam*u*length)
 s=F(1);peak=0
 for y in (*w,256):s*=P.observe(y);peak=max(peak,len(P.W))
 assert lo<=s<=hi and P.P.phase==1 and sum(P.law())==1
 R=dict(scope='one shortest actual TRAIN source field from restored full RCP1 as exact reference parity, no quality/test',raw_bytes=len(w),normalized_rows=len(w)+2,whole_field_directed_parity=True,exact_product_numerator_bits=s.numerator.bit_length(),exact_product_denominator_bits=s.denominator.bit_length(),peak_live_reference_states=peak,next_query_row_normalized=True,fields_after=P.P.fields,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase395_online_role_check.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':check(Path('phase394_portable_role_checkpoint.private.bin').read_bytes(),min((a for a,b in fields()),key=len))
