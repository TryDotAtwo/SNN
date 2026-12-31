from phase75_sync_inside import *
from phase75_sync_grammar_fit import h
import json,resource
from time import perf_counter

def main():
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();J=json.load(open('phase75_sync_acquisition.json'));assert h(raw)==J['source_sha'];mem=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;budget=J['budget'];V={}
 for k in ('initial','inverse'):
  z=tuple(sorted(bytes.fromhex(w)for w in json.load(open('phase75_sync_'+k+'_rules.json'))));M=WeightedModel(Model(b'',b'\n',z,(1,1)),(1,)*len(z));cp=M.wire();assert WeightedModel.read(cp).wire()==cp
  u=perf_counter();ns,m,P=M.table(raw,mem,max(.001,budget-(u-t)),return_inside=True);m.update(semantic_only_bytes=len(cp),rules=len(z),sha=h(cp),ns_sha=h(ns),seconds=perf_counter()-u,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase75_sync_weighted_'+k+'.head').write_bytes(cp);Path('phase75_sync_weighted_'+k+'.nsl').write_bytes(ns);V[k]=m;print(k,m,flush=True)
 Path('phase75_sync_inside_source.json').write_text(json.dumps(dict(scope='actual source causal weighted derivation normalized output law, no test; unresolved explicitly',arms=V,seconds=perf_counter()-t),indent=2));print('done',perf_counter()-t,flush=True)
if __name__=='__main__':main()
