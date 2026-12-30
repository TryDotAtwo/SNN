"""Audit CLUTRR alpha-equivalent duplicate raw prompts, without touching the official test.
Grounded slots are ONLY bracketed story spans and the two literal arguments of the query.
No lexical substitutions, no hidden semantic graph, no case or punctuation normalization.
Strong key equality = identical preserved literal pieces and identically repeated slot variables.
"""
import ast,collections,csv,hashlib,io,json,re,time,urllib.request
import clutrr_driver as d
def parse(row):
    a,b=ast.literal_eval(row['query']);S=row['story'];raw=(S+'\n'+a+'\t'+b+'\n').encode();text=row.get('target_text') or d.LABELS[int(row['target'])]
    return raw,key(S,(a,b)),text
def key(s,ab):
    ids={};out=[];i=0;n=0
    for m in re.finditer(r'\[([^\[\]]+)\]',s):
        out.extend(((0,s[i:m.start()]),(1,ids.setdefault(m[1],len(ids)))));i=m.end();n+=1
    out.append((0,s[i:]));seen=tuple(x in ids for x in ab)
    for a in ab:out.append((2,ids.setdefault(a,len(ids))))
    return tuple(out),n,seen
def once(split):
    raw=urllib.request.urlopen(d.baseurl+split+'.csv',timeout=50).read();assert hashlib.sha256(raw).hexdigest()==d.pins[split]
    rows=list(csv.DictReader(io.StringIO(raw.decode())));rows.sort(key=lambda x:hashlib.sha256(x['id'].encode()).digest())
    items=[parse(x) for x in rows];k=z=0
    for p,(key,n,seen),label in items:
        length=len(p)+len((label+'\n').encode())
        if z+length>65536:break
        z+=length;k+=1
    return items,items[:k]
def mapping(items):
    r=collections.defaultdict(collections.Counter);a=collections.defaultdict(collections.Counter)
    for p,(k,n,s),l in items:r[p][l]+=1;a[k][l]+=1
    return r,a
def count(ref,vals):
    r,a=mapping(ref);counts=collections.Counter();matched=0;anchors=0
    for p,(k,n,seen),l in vals:
        counts['rows']+=1;counts['story_has_bracketed_slot']+=bool(n);counts['both_query_args_in_story_slots']+=all(seen)
        if p in r:counts['raw_exact']+=1
        if k in a:
            counts['alpha_match_total']+=1;counts['alpha_only_beyond_exact']+=p not in r
            counts['alpha_any_equal_label']+=l in a[k];counts['alpha_conflicting_train_labels']+=len(a[k])>1
            mode=min(a[k],key=lambda label:(-a[k][label],label));counts['alpha_train_mode_correct_if_covered']+=mode==l
            if p not in r:counts['alpha_only_mode_correct']+=mode==l
        else:counts['not_even_alpha_matched']+=1
    return dict(counts)
def main():
    st=time.perf_counter();train,fit=once('train');val,sel=once('validation');out={}
    for k,ref in [('fit335',fit),('official_train9074',train)]:
        out[k]={}
        for v,vs in [('selected356',sel),('official_validation2020',val)]:out[k][v]=count(ref,vs)
    print(json.dumps(dict(comparisons=out,train=len(train),val=len(val),heldout_test_opened=False,wall_s=time.perf_counter()-st),indent=2))
if __name__=='__main__':main()