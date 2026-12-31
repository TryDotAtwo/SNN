"""Single prospective frozen continuous scale panel; no training.
All required CPs and optional accepted program mixture are checksummed before extraction.
"""
import sys,struct,time,hashlib,json,subprocess,math,os
from pathlib import Path
import numpy as np
ROOT=Path('.')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(args):
    a=time.perf_counter();r=subprocess.run(args,check=True,capture_output=True,text=True);return r.stdout,time.perf_counter()-a
def jrun(args):
    s,t=run(args);return json.loads(s),t
def filesz(p):return Path(p).stat().st_size
def ev(cp,raw,path):
    return jrun([sys.executable,'integer_attention_events.py',cp,raw,path])[0]
def rawnll(path):
    b=Path(path).read_bytes();K,T=struct.unpack_from('<II',b);x=np.frombuffer(b,dtype=np.dtype([('q','<u2'),('y','u1'),('b','<u8')]),offset=8);assert len(x)==T
    return float(np.sum(64.-np.log2(x['b'].astype(float)),dtype=np.longdouble))
def full(base,module,out):
    b=Path(base).read_bytes();m=Path(module).read_bytes();Path(out).write_bytes(b'IAC1'+struct.pack('<I',len(b))+b+m)
def packet_ppm(path):return struct.unpack('<BI',Path(path).read_bytes()[4:])
if __name__=='__main__':
    assert Path('warpeace_scale_program_mix_verified.ready').exists(),'program-mix proposal must be verified before seal'
    st=time.perf_counter();pre='warpeace_scale_';raw=pre+'conditional.raw';N=262144
    assert not Path(raw).exists() and not Path(pre+'frozen.json').exists(),'one-use seal already opened or freeze exists'
    base=pre+'base_model.bin';rawfull=pre+'combined_model.bin';gru=pre+'gru.bin';bs=pre+'bayes_simple.bin';ba=pre+'bayes_adapt.bin';ad=pre+'experts_direct.bin';ag=pre+'experts_global.bin';pc=pre+'ppm_capped.bin';pf=pre+'ppm_full.bin'
    F=[base,rawfull,gru,bs,ba,ad,ag,pc,pf]
    result=json.loads(Path(pre+'program_mix.json').read_text());ap=pre+'program_mix.bin' if result['accepted'] else None
    if ap:F.append(ap)
    small=['warpeace_base_model.bin','warpeace_bayes_simple.bin','warpeace_experts_direct.bin','warpeace_combined_model.bin'];F+=small
    # Actual portable model files frozen before any sealed extraction.
    for m in [bs,ba,ad,ag]+([ap]if ap else []):
        name=m[:-4]+'_full.bin';full(base,m,name);F.append(name)
    freeze=dict(models=[dict(file=p,bytes=filesz(p),sha=sha(p))for p in F],scope='One prospective continuous 262144B PG2600 [2752512,3014656); no post-score training; all prior smaller CPs secondary only')
    with open(pre+'frozen.json','x') as f:json.dump(freeze,f,indent=2)
    assert not Path(raw).exists(),'sealed source already extracted; no automatic rerun'
    s=Path('warpeace_source.txt').read_bytes();assert hashlib.sha256(s).hexdigest()=='2d5bb2ad5f422765e714617e21fa31bbaf8958aa79682c86fca6660fcc5d1b2b';a=s.index(b'\n',s.index(b'*** START OF'))+1;v=s[a+2752512:a+3014656];assert len(v)==N
    Path(raw).write_bytes(v);print('OPENED',N,sha(raw),flush=True)
    # Remain single-run, save progressive measured evidence before long controls.
    E=pre+'conditional.events';EF=pre+'conditional_combined.events';e=ev(base,raw,E);eF=ev(rawfull,raw,EF)
    R=dict(source=sha(raw),bytes=N,compiled=e,compiled_full=eF,rows=[],exact_comparisons={})
    def save():Path(pre+'conditional_result.json').write_text(json.dumps(R,indent=2))
    def add(name,bits,wire,sec=None,extra=None):
        row=dict(name=name,bits=bits,bpb=bits/N,wire=wire,priced_bits=bits+8*wire,seconds=sec)
        if extra:row.update(extra)
        R['rows'].append(row);print(row,flush=True);save()
    add('large_raw_base',rawnll(E),filesz(base),extra={'compiled_bytes':e['compiled']['quotient_payload_bytes']})
    # Exact relative score of single-state Bayesian models and large raw comparator.
    out,t=run(['./bayesian_state_cert',E,bs,ba,'RAW:'+EF,str(filesz(rawfull)-filesz(base))]);R['exact_comparisons']['bas_and_raw']=out
    for p,name in [(bs,'large_simple'),(ba,'large_adapt')]:
        line=next(x for x in out.splitlines()if x.startswith(p));n=float(line.split()[2]);add(name,n,filesz(base)+8+filesz(p),extra={'dense_count_bytes':e['states']*257*8})
    line=next(x for x in out.splitlines()if x.startswith('FULL_RAW'));add('large_full_raw',float(line.split()[2]),filesz(rawfull),extra={'compiled_bytes':eF['compiled']['quotient_payload_bytes']})
    selector=json.loads(Path(pre+'experts_selector.json').read_text())['selected'];cd='scale-conditional-'+selector.split('/')[-1]+'-'+sha(E)
    for p,q,name in [(bs,ad,'large_direct_experts'),(ad,ag,'large_global_experts')]:
        z,t=jrun([selector,E,p,q,cd]);R['exact_comparisons'][name]=z;add(name,z['new_bits'],filesz(base)+8+filesz(q),t,{'dense_count_bytes':e['states']*257*8,'posterior_state_width':'unbounded exact; separate runtime benchmark'})
    if ap:
        z,t=jrun(['./program_mixture_cert',E,ag,ap,'APX1-scale-conditional-'+sha(E)]);R['exact_comparisons']['large_program_mix']=z;add('large_program_mix',z['new_bits'],filesz(base)+8+filesz(ap),t,{'dense_count_bytes':e['states']*257*8,'PPM_arena':result['PPM_arena'],'posterior_state_width':'unbounded exact; memory larger'})
    # GRU continuous primary and PPM same continuous history.
    z,t=jrun([sys.executable,'gru_continuous_eval.py',raw,gru]);add('large_int8_GRU',z['bits'],z['wire'],t,{k:v for k,v in z.items()if k not in ('bits','bpb','wire','seconds')})
    for p,name in [(pc,'PPM_capped'),(pf,'PPM_full')]:
        d,n=packet_ppm(p);z,t=jrun(['./ppm_control',raw,str(d),str(n*12)]);add(name,z['bits'],filesz(p),t,{k:v for k,v in z.items()if k not in ('bits','bpb','bytes')})
    # Secondary historical transfer on identical panel (different training segments).
    Es=pre+'conditional_small.events';Efs=pre+'conditional_small_full.events';ev(small[0],raw,Es);ev(small[3],raw,Efs)
    z,t=jrun(['./expert_mixture_cert_shared',Es,small[1],small[2],'AEX1-small-transfer-'+sha(Es)]);R['exact_comparisons']['small_direct_transfer']=z;add('small_direct_transfer',z['new_bits'],filesz(small[0])+8+filesz(small[2]),t,{'scope':'secondary different training segment, not scaling law'})
    add('small_full_raw_transfer',rawnll(Efs),filesz(small[3]),extra={'scope':'secondary different training segment'})
    R['total_eval_wall']=time.perf_counter()-st;save();print('DONE',R['total_eval_wall'],flush=True)
