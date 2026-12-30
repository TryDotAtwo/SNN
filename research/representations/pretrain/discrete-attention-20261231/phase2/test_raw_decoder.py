import itertools,json,math
from fractions import Fraction as F
from raw_decoder import fit_one_readout,entry,wire
from raw_synthesis import logprobs
raw=[b'X K',b'X KK'];ws=[130,170];q=[[1/256]*len(d) for d in raw];D=4
op={'delimiters':[32],'writes':[],'read':['h',0],'mix_gate':'relation-copy'}
a,meta=fit_one_readout(raw,q,op,D,doc_weights=ws);off={'denominator':D,'weight':0,'off':True}
def objective(cp):
    h=m=0
    for d,b,w in zip(raw,q,ws):
        _,n,z=logprobs(cp,d,b,True);h+=w*z;m+=w*(n-z)
    k=cp['weight'];return F(D+255*k,D)**h*F(D-k,D)**m/F(2)**(8*(len(wire(cp))-len(wire(off))))
best=objective(off);count=1
# superset of all finite observed prefixes plus an unsupported option 'Q'. None designates no entry.
for fallback,k,a0,a1 in itertools.product(range(2),range(1,D),[None,b'',b'X',b'X ',b'Q'],[None,b'',b'K',b'KK',b'Q']):
    ent=([] if a0 is None else [entry(None,a0)])+([] if a1 is None else [entry(b'X',a1)])
    if not ent and not fallback:continue
    op2=op if not ent else dict(op,decoder_blob_hex=(bytes([fallback])+b''.join(sorted(ent))).hex())
    cp={'denominator':D,'weight':k,'off':False,'op':op2};best=max(best,objective(cp));count+=1
assert objective(a)==best, (a,meta)
# K was not in the document when predicting after X; stored external decode, not copy.
print(json.dumps({'exact_complete_syntax_budget_comparisons':count,'two_part_net_nats':meta['two_part_net_nats'],'selected':a,'head_bytes':meta['head_bytes']}))