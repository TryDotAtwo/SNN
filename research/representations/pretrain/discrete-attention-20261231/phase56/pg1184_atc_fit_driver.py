from context_residual_raw import *
import json,resource
meta=json.loads(Path('pg1184_ctp.json').read_text());prov=json.loads(Path('pg1184_ctp_provenance.json').read_text())
old=json.loads(Path('pg1184_atb.json').read_text())
assert old['head_bytes']==0 and meta['fit_sha256']==prov['fit_sha256'] and meta['checkpoint_sha256']==prov['checkpoint_sha256']
assert not Path('pg1184_atc.json').exists() and not Path('pg1184_atc.bin').exists()
avail=int(next(l.split()[1]for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')))*1024
named=meta['events_bytes']+meta['raw_bits']*17+meta['contexts']*64
tablecap=avail//2-named;assert tablecap>0
budget=250.02951400899474-old['total_seconds']
start=time.perf_counter()
data,z=fit_res('pg1184_ctp.events','pg1184_fit.raw','pg1184_ctp.bin','pg1184_fit_metadata.json',299,budget,tablecap)
z['ledger_sha256']=prov['events_sha256'];z['scope']='FIT only, same frozen CTP1, prereg base-residual architecture pivot, ATB retained; no heldout'
z['remaining_cap_after_ATB_seconds']=budget
if data:
 Q,K,p,b,t=read_res(data)
 E,Y,C0=load_events('pg1184_ctp.events','pg1184_fit.raw','pg1184_ctp.bin')
 A=lib_res();q=np.zeros(C0,dtype=np.int8);k=q.copy();a,d,m=prepare(A,E,Y,C0,p,q,k)
 fee=len(prefix_wire(q,k))+len(uv(p));g,s=optimize(A,a,d,m,fee,seconds=max(0,budget-(time.perf_counter()-start)),max_table_bytes=tablecap,max_extra_bytes=299)
 c=res_wire(q,k,p,g[0],g[1]);Path('pg1184_atc_zero.bin').write_bytes(c)
 z['zero_bank_control']=dict(bytes=len(c),paid_bounds=[str(g[2]),str(g[3])],selector=s)
z['total_seconds_with_control']=time.perf_counter()-start
Path('pg1184_atc.bin').write_bytes(data);Path('pg1184_atc.json').write_text(json.dumps(z,indent=2,default=str))
print(json.dumps(z,default=str))
