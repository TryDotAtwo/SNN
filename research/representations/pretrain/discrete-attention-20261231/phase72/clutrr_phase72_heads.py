from clutrr_phase68_heads import *
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase72_fit.raw').read_bytes();S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());Z=list(contexts(raw));A=tuple(sorted({z.split(b'\n')[-1]+b'\n\n'for z in raw.split(b'\n\n')if z}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();old=json.load(open('clutrr_phase68_heads_result.json'));scale=len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;J={}
 for k in ('global','path'):
  J[k]=train(raw,Z,A,S,B,k,old[k]['seconds']*scale,'clutrr_phase72_'+k)
 Path('clutrr_phase72_heads_result.json').write_text(json.dumps(J,indent=2));print('done',{k:(len(v['stages']),v['seconds'])for k,v in J.items()},'total',perf_counter()-t)
