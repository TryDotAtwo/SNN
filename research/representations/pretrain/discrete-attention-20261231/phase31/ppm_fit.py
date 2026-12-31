"""Select finite tested PPM order from same FIT; byte context span ≤128 bits."""
from pathlib import Path
import math,sys,json,subprocess,struct,time
raw=sys.argv[1];N=Path(raw).stat().st_size;mem=int(sys.argv[2]);out=sys.argv[3];R={}
for name in ('capped','full'):
    rows=[]
    for d in range(17):
        cap=mem if name=='capped' else 12*(2+N*(3*d+1))
        p=json.loads(subprocess.check_output(['./ppm_control',raw,str(d),str(cap)]))
        rows.append(p);print(name,p['order'],p['bpb'],p['used_bytes'],p['dropped'],flush=True)
    z=min(rows,key=lambda p:p['bits']);cp=b'PPM1'+struct.pack('<BI',z['order'],z['cap_bytes']//12)
    Path(out+'_'+name+'.bin').write_bytes(cp);R[name]=dict(rows=rows,selected=z,wire=len(cp))
Path(out+'.json').write_text(json.dumps(R,indent=2))
print('FROZEN',[(k,v['selected']['order'],v['selected']['bpb'])for k,v in R.items()],flush=True)
