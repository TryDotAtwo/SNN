from pathlib import Path
import subprocess,time,json
p=Path('phase81_pg1228_test.raw');N=p.stat().st_size;rows=[]
for args,dec in [(['gzip','-9','-n'],['gzip','-d']),(['bzip2','-9'],['bzip2','-d']),(['xz','-9'],['xz','-d']),(['zstd','-19','-q','--no-progress'],['zstd','-d','-q'])]:
 t=time.monotonic();z=subprocess.run(args,input=p.read_bytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;dt=time.monotonic()-t
 y=subprocess.run(dec,input=z,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout;assert y==p.read_bytes()
 rows.append({'tool':args,'actual_file_bytes':len(z),'bits_per_byte':8*len(z)/N,'encode_s':dt})
d={'scope':'post-hoc lossless physical code comparator on previously scored Darwin prefix; not causal marginal NLL or matched training; exact decode checked','raw_bytes':N,'rows':rows}
Path('phase85_compression_reference.json').write_text(json.dumps(d,indent=2));print(rows)
