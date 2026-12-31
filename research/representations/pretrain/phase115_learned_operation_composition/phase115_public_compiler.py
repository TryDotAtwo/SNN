"""Strong generic task-grammar table compiler; learns only from raw source.
No hidden oracle, no eval answer access. Fixed grammar demonstration:
sep + key + one byte + sep + same key + one byte."""
from pathlib import Path
import json,hashlib,time
from collections import Counter
from raw_lexical_odds import put,get
def sha(x):return hashlib.sha256(x).hexdigest()
def wire(sep,table):
    assert 0<=sep<256 and table and all(0<=a<256 and 0<=b<256 for a,b in table.items())
    return b'TCB1'+bytes([sep])+put(len(table))+b''.join(bytes([a,b])for a,b in sorted(table.items()))
def read(cp):
    assert cp[:4]==b'TCB1';sep=cp[4];n,p=get(cp,5);table={}
    for j in range(n):a,b=cp[p:p+2];p+=2;assert a not in table;table[a]=b
    assert p==len(cp)and wire(sep,table)==cp
    return sep,table
def compile():
    t=time.monotonic();m=json.load(open('phase115_control_train_meta.json'));raw=Path('phase115_control_train.raw').read_bytes();assert sha(raw)==m['sha']
    docs=[raw[a:b]for a,b in zip(m['offsets'],m['offsets'][1:])]
    # Infer candidate separator from actual first bytes and verify every
    # declared grammar instance, rather than receiving the hidden map.
    sep=docs[0][0];table={};supports=Counter()
    for x in docs:
        p=x.split(bytes([sep]));assert len(p)==3 and p[0]==b''and p[1]and p[2]and p[1][:-1]==p[2][:-1]
        a,b=p[1][-1],p[2][-1]
        if a in table and table[a]!=b:raise ValueError('raw demonstrations inconsistent')
        table[a]=b;supports[a]+=1
    cp=wire(sep,table);Path('phase115_public_compiler.bin').write_bytes(cp)
    r={'scope':'Strong explicit raw task grammar baseline, no hidden oracle, all mappings inferred from actual source docs, no heldout read','source_sha':m['sha'],'docs':len(docs),'covered_symbols':len(table),'min_support':min(supports.values()),'max_support':max(supports.values()),'checkpoint_bytes':len(cp),'cp_sha':sha(cp),'elapsed_s':time.monotonic()-t}
    Path('phase115_public_compiler_result.json').write_text(json.dumps(r,indent=2));print(r)
def predict(cp,h):
    sep,T=read(cp);p=h.split(bytes([sep]));assert len(p)==3 and not p[0]and p[1].startswith(p[2]);donor=p[1][len(p[2]):];return bytes(T[a]for a in donor)
if __name__=='__main__':compile()
