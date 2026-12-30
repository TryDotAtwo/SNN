"""Independent frozen residual head audit on already-used CLUTRR development ONLY.
Dependency aliases follow bootstrap: clutrr_driver, residual, raw_synthesis, raw_selective_writes.
No format fit, program change, official test or held out factorial. """
import ast,csv,io,urllib.request,hashlib,base64,gzip,math,json,sys,time
from collections import Counter
import clutrr_driver as d
import raw_residual_specialist as residual
def main():
    st=time.perf_counter();wrap=json.load(open(sys.argv[1]));raw=gzip.decompress(base64.b64decode(wrap['data']));assert hashlib.sha256(raw).hexdigest()==wrap['uncompressed_sha256']=='1611b016db4e1af34aa96cf804c6ab4e61d591f39dd8e2ef2228e288b8804651'
    cp=json.loads(raw);a,_=d.get('train');v,_=d.get('validation'); labels=sorted({y for p,y in a});aa={p for p,y in a}
    z=urllib.request.urlopen(d.baseurl+'train.csv',timeout=40).read();assert hashlib.sha256(z).hexdigest()==d.pins['train'];full=set()
    for row in csv.DictReader(io.StringIO(z.decode())):
        u,w=ast.literal_eval(row['query']);full.add((row['story']+'\n'+u+'\t'+w+'\n').encode())
    def evalone(doc):
        bp=residual.base_probs(cp['base'],cp['base_order'],doc); val=bp
        for s in cp['sources']:val=residual._apply(s,doc,val)
        return val,bp
    box=[]; s=time.perf_counter();nchanged=0
    for p,y in v:
        alt,bg=evalone(p+y);t=len(p); z=[{},{}];cdf=[math.fsum(math.log(u) for u in alt),math.fsum(math.log(b) for b in bg)]; ans=[math.fsum(math.log(u) for u in alt[t:]),math.fsum(math.log(b) for b in bg[t:])]
        altered=False
        for c in labels:
            if c==y:v1,v0=alt,bg
            else:v1,v0=evalone(p+c);assert v1[:t]==alt[:t] and v0[:t]==bg[:t]
            if v1[t:]!=v0[t:]:altered=True
            for tab,prob in zip(z,(v1,v0)):tab[c]=math.fsum(math.log(x) for x in prob[t:])
        q0=d.winner(z[0])==y;q1=d.winner(z[1])==y
        dif=sum(math.log(u/b) for u,b in zip(alt,bg));ady=sum(math.log(u/b) for u,b in zip(alt[t:],bg[t:]));changed=sum(u!=b for u,b in zip(alt,bg))
        box.append((p,len(p+y),len(y),cdf,ans,q0,q1,dif,ady,changed,altered))
    out={}
    for name,mask in [('all',lambda p:True),('not-in-fitted-train',lambda p:p not in aa),('not-in-entire-official-train',lambda p:p not in full)]:
        rs=[r for r in box if mask(r[0])];b=sum(r[1] for r in rs);ny=sum(r[2] for r in rs)
        out[name]=dict(rows=len(rs),bytes=b,answer_bytes=ny,bpb=[-sum(r[3][j] for r in rs)/b/math.log(2) for j in (0,1)],
             answer_bpb=[-sum(r[4][j] for r in rs)/ny/math.log(2) for j in (0,1)],
             correct=[sum(r[j] for r in rs) for j in (5,6)],
             improvements=sum(r[5] and not r[6] for r in rs),regressions=sum(r[6] and not r[5] for r in rs),
             raw_gain_nats=sum(r[7] for r in rs),answer_gain_nats=sum(r[8] for r in rs),
             changed_true_stream_positions=sum(r[9] for r in rs),prompts_with_at_least_one_changed_candidate_path=sum(r[10] for r in rs))
    print(json.dumps(dict(frozen_sha256=wrap['uncompressed_sha256'],compressed_bytes=wrap['gzip_bytes'],uncompressed_bytes=len(raw),sources=cp['sources'],
        comparisons='candidate first; same frozen BOS-aware Witten-Bell second',results=out,full_eval_wall_s=time.perf_counter()-s,total_wall_s=time.perf_counter()-st,
        official_test_opened=False),indent=2))
if __name__=='__main__':main()
