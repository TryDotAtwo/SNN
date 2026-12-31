"""Rebuild authorized generator envelopes from pinned PrOntoQA v1 JSON.
No generator output is included with this research; run official generator.
For validation only question/query are extracted (no answers, proofs).
"""
from pathlib import Path
import hashlib,json,base64,sys
B=lambda x:base64.b64encode(x.encode()).decode()
V='066f73fc70bfaa92ed2476fd3c41b4951ad6e63a'
def main(root,mode,out):
    root=Path(root);train=mode=='TRAIN';assert train or mode=='RAW_QUERY_VALIDATION'
    hops=(1,2)if train else(3,4);seeds={h:int.from_bytes(hashlib.sha256(f'{V}:{mode}:hop:{h}'.encode()).digest()[:4],'big')for h in hops};src=[]
    for h in hops:
        p=root/f'{h}hop_random_seed{seeds[h]}.json';X=json.loads(p.read_text());A=[]
        for key,v in sorted(X.items(),key=lambda z:int(z[0].removeprefix('example'))):
            r=v['test_example'];i=f'h{h}:{int(key.removeprefix("example"))}'if train else f'{h}:{key}';x=r['question'];q=r['query'];A.append((i,x,q,r['answer']if train else None))
        src.append(A)
    N=0;I=[];A=[];stop=False
    for pair in zip(*src):
        for i,x,q,a in pair:
            v=len(x.encode())+len(q.encode())
            if N+v>435294:stop=True;break
            N+=v;I.append(dict(id=i,source=B(x),query=B(q)))
            if train:A.append(dict(id=i,answer=B(a)))
        if stop:break
    sep=None if train else(',',':')
    z=''.join(json.dumps(r,separators=sep)+'\n'for r in I);Path(out+'_inputs.jsonl').write_text(z)
    if train:Path(out+'_answers.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in A))
    print(dict(mode=mode,rows=len(I),bytes=N,input_sha256=hashlib.sha256(z.encode()).hexdigest(),seeds=seeds))
if __name__=='__main__':main(*sys.argv[1:])
