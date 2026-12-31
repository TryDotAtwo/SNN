from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import hashlib,json,sys,numpy as np
from raw_semantic_deploy_world import Semantic,base_params
from raw_semantic_launch_world import pack
from raw_semantic_heads import read_contexts,prepare
from semantic_shared_renewal_io import Prepared,midpoint
from semantic_raw_training import Onsets,normalized_adjoint
from semantic_wca_coordinate import MarkedBank,optimize_raw
from raw_semantic_gate_select_world import logR
def main(prefix,rawfile,ctxrows,inc,out,seconds):
 t=perf_counter();end=t+float(seconds);N=json.load(open(prefix+'_raw_ppm_result.json'));raw=Path(rawfile).read_bytes();G=Semantic(Path(inc).read_bytes());assert G.kind=='weighted';W=G.M
 S,Z,dep,s,A,Y,menu=prepare(raw,read_contexts(ctxrows),G.C);assert tuple(S)==G.S and tuple(A)==G.A and s==G.s
 O=Onsets(raw,Z,G.A);P=O.laws(W,end);ns=O.table(P);assert ns==Path(prefix+'_launch_weighted.nsl').read_bytes()
 d,cap,K,a,b=base_params(G.base);mem=N['AS_cap']-cap-64*len(raw);T=Prepared('./libsemantic_shared_renewal_io.so',raw,d,cap,K,a,b,mem,end-perf_counter())
 old,sem,post=T.posterior(ns,*G.gate,mem,end-perf_counter());D,bb,ss,split=O.split(P,[midpoint(x)for x in old],[midpoint(x)for x in sem]);E,H=normalized_adjoint(W,D,end);grad=E.sum(axis=2);c=len(S)
 # One coordinate ranked by actual full latent posterior gradient, all
 # pairs compete. Exact finite physical-width search chooses replacement.
 pair=max(((i,j)for i in range(c)for j in range(c)),key=lambda p:(abs(float(grad[p])),-p[0],-p[1]))
 v=W.exponents.get(pair,0);L,H0=-64,63
 if not L<=v<=H0:raise RuntimeError('incumbent outside one-byte exponent offer')
 p0=perf_counter();B=MarkedBank(W,O.descriptors,pair,deadline=end);prep=perf_counter()-p0
 build=lambda X:pack(G.C,G.s,'weighted',X.wire(),*G.gate,G.base)
 X,x,cp,res=optimize_raw(B,O,T,G.gate,L,H0,build,len(G.base),deadline=end)
 T.close();Path(out+'_selected.bin').write_bytes(cp);r=dict(scope='one actual full raw repeated-use viability coordinate, no TEST',pair=pair,old_exponent=v,selected_exponent=x,rank_gradient=float(grad[pair]),domain=[L,H0],prep_seconds=prep,posterior=post,posterior_split=split,coordinate=res,bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),seconds=perf_counter()-t);Path(out+'_result.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='coordinate'});print({k:res[k]for k in ('accepted','complete','paid_gain_bits','work','seconds')})
if __name__=='__main__':main(*sys.argv[1:])
