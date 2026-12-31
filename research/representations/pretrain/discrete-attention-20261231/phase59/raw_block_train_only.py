"""Preregistered single TRAIN-only invocation. No TEST path argument,
no other file/corpus access. Strict parent-pinned frame SHA/IDs and bytes.
"""
import time,resource,hashlib,base64,json,sys,os,math
from pathlib import Path
T0=time.perf_counter();CAP=129.031;end=T0+CAP
P0=Path('/workspace/scratch/d8164a286e1c/prontoqa_train_inputs.jsonl');P1=Path('/workspace/scratch/d8164a286e1c/prontoqa_train_answers.jsonl')
SHA0='95ec8ddb6400bdbb4bf16f2a6e4f788a724d7d1e5af29c15c84ab7e2a320d789';SHA1='921928cb41f36a89cd6bcc29b11c4ead6de830f7599a3268e97116db85f13363'
# Use at most half the actual host available memory, enforced as the
# address-space soft+hard limit before numerical modules/data are loaded.
mem=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2
r0,r1=resource.getrlimit(resource.RLIMIT_AS);mem=min(mem,r1)if r1!=resource.RLIM_INFINITY else mem;resource.setrlimit(resource.RLIMIT_AS,(mem,mem))
from fractions import Fraction as F
from raw_block_search import Search
from raw_block_codec import off,unpack
from bcd_chart_aux import join,negate,bounds
from ctw_mdl import Refuse

def frames(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h
 a=[json.loads(s)for s in b.splitlines()];assert len(a)==1000 and len({x['id']for x in a})==1000
 return a
I=frames(P0,SHA0);Z=frames(P1,SHA1);A={x['id']:base64.b64decode(x['answer'],validate=True)for x in Z};assert set(A)=={x['id']for x in I}
D=tuple(tuple(base64.b64decode(x[k],validate=True)for k in ('source','query'))for x in I);Y=tuple(A[x['id']]for x in I);del I,Z,A
S=tuple(sorted(set(Y)));P=tuple(sum(a==s for a in Y)+1 for s in S);N=len(D);C=len(S)
# Pre-specified observed CPU planning cost from the completed source-only
# controls: max(0.081978/58, 0.566442/1355) s per actual partition
# state. This isn't a wall guarantee; every search node checks deadline.
# Coarse named cap for state records also derived from actual memory,
# count/case/feature-ID size (code/limb scratch charged in OS cap).
sec_per_state=max(0.081978/58,0.566442/1355);remaining=max(0,end-time.perf_counter());rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;slack=max(0,mem-rss)
state_charge=sys.getsizeof(())+sys.getsizeof((1<<N)-1)+N*(sys.getsizeof((0,0))+sys.getsizeof(0)+sys.getsizeof(F(1,1)))
state_cap=min(int(remaining/sec_per_state),slack//max(1,state_charge));group_cap=state_cap
# Actual count-box named record charge. OS cap still includes dict
# capacity, suffix automaton, heap, row caches, interpreter and limbs.
count_charge=sys.getsizeof({0:0})+sys.getsizeof(((),(),(),0,True))+3*(sys.getsizeof(tuple([0]*C))+C*sys.getsizeof(N))+sys.getsizeof(N*(1<<(8*N).bit_length()))
cache_cap=slack//max(1,count_charge)
meta=dict(fit_scope='1000 parent-authorized TRAIN rows only, exact RAW decoded source/query and finite answer labels; no TEST',input_sha256=SHA0,answer_sha256=SHA1,seconds_cap=CAP,half_available_memory_AS_bytes=mem,RLIMIT_AS=resource.getrlimit(resource.RLIMIT_AS),memory_preflight_RSS_bytes=rss,partition_state_cap=state_cap,partition_record_planning_bytes=state_charge,group_cap=group_cap,box_cache_cap=cache_cap,box_cache_record_planning_bytes=count_charge,source_state_cost_seconds=sec_per_state,row_mode='exact complete canonical row tiers; partial group/partition on actual cap',node_cap='deadline only; no fixed feature cutoff',vertices='all possible box corners while deadline; class count actual',load_seconds=time.perf_counter()-T0)
try:
 R=Search(D,Y,deadline=end,mode='exact',partition_cap=state_cap,group_cap=group_cap,bound_cache_cap=cache_cap);M,L=R.run();b0=tuple(R.rows.base_bag.items());g=R.g;z=join(b0,g);l,u=bounds(negate(z),1);a,b=bounds(negate(b0),1);meta.update(status=L['status'],search=L,baseline_bytes=len(R.rows.prior.wire()),baseline_paid_NLL=[str(a),str(b)],bytes=len(M.wire()),paid_NLL=[str(l),str(u)],raw_NLL=[str(l-8*len(M.wire())),str(u-8*len(M.wire()))],delta_vs_reported_OFF1_paid_bits=[float(l)-1158.8436,float(u)-1158.8436],checkpoint_sha256=hashlib.sha256(M.wire()).hexdigest());Path('raw_block_train_selected.bin').write_bytes(M.wire())
except (MemoryError,Refuse) as e:
 M=unpack(off(S,P));meta.update(status='unresolved preparation',detail=str(e),bytes=len(M.wire()));Path('raw_block_train_selected.bin').write_bytes(M.wire())
meta.update(seconds=time.perf_counter()-T0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('raw_block_train_result.json').write_text(json.dumps(meta,indent=2));print(json.dumps({k:v for k,v in meta.items()if k!='search'}))
