#!/usr/bin/env python3
"""Inspect pinned actual doctest documentation without executing or importing target code.
Model corpora are complete natural decoded Python docstrings (exact UTF-8 encoding of
the actual scalar docstring value), or literal RST/MD files. AST/doctest metadata is
diagnostic/external evaluator only. No target labels or paths in raw docs output."""
import argparse,ast,doctest,tarfile,hashlib,json,collections,io,tokenize,base64,sys
from pathlib import PurePosixPath
REV="16fa855354eb7bcabd3fe10993841e03b1382692"
ARCH_SHA="8b71feeebef29d749b993777ef893315239c3101c1ce31b349c1922895d55380"
P=doctest.DocTestParser()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(ds):
    H=hashlib.sha256()
    for b in ds:H.update(len(b).to_bytes(8,'little'));H.update(b)
    return H.hexdigest()
def split(path):
    i=hashlib.sha256(path.encode()).digest()[0] >> 6
    return "diag" if i==0 else "sealed" if i==1 else "train"
def op(n):
    if isinstance(n,ast.Call):
        f=n.func
        def label(v):
            if isinstance(v,ast.Name):return v.id
            if isinstance(v,ast.Attribute):return label(v.value)+'.'+v.attr
            return '<'+type(v).__name__+'>'
        return "call:"+label(f)
    if isinstance(n,(ast.BinOp,ast.UnaryOp,ast.BoolOp)):
        return type(n).__name__+':'+type(n.op).__name__
    if isinstance(n,ast.Compare):return 'Compare:'+','.join(type(x).__name__ for x in n.ops)
    if isinstance(n,ast.Subscript):return 'Subscript'
    return None
def shape(n,env,callee=False):
    if isinstance(n,ast.Name):
        return ('callee',n.id) if callee else ('name',env.setdefault(n.id,len(env)))
    if isinstance(n,ast.Constant):return ('constant',type(n.value).__name__)
    if isinstance(n,ast.Call):return ('Call',shape(n.func,env,True),tuple(shape(x,env) for x in n.args),tuple((x.arg,shape(x.value,env)) for x in n.keywords))
    if isinstance(n,ast.Attribute):return ('Attribute',shape(n.value,env,callee),n.attr)
    if isinstance(n,ast.AST):return (type(n).__name__,tuple((k,shape(v,env)) for k,v in ast.iter_fields(n) if k!='ctx'))
    if isinstance(n,list):return tuple(shape(x,env) for x in n)
    return n
def syntax(source):
    try:m=ast.parse(source,mode='exec')
    except Exception:return None
    if len(m.body)!=1 or not isinstance(m.body[0],ast.Expr):return None
    root=m.body[0].value;ops=[];edges=set();depth=0
    def walk(n,par=None,d=0):
        nonlocal depth
        p=op(n)
        if p:
            ops.append(p);d+=1;depth=max(depth,d)
            if par:edges.add((par,p))
            par=p
        for x in ast.iter_child_nodes(n):walk(x,par,d)
    walk(root)
    return dict(depth=depth,ops=tuple(sorted(set(ops))),edges=tuple(sorted(edges)),shape=repr(shape(root,{})))
def records(text):
    # Mapping to raw UTF-8 stream is checked before exact-output eligibility.
    # No call to DocTestRunner, eval, exec, import target library, or source executor.
    lines=text.splitlines(keepends=True)
    try:examples=P.get_examples(text)
    except ValueError:return None
    if not examples:return None
    out=[]
    for e in examples:
        a=e.lineno;b=a+len(e.source.splitlines());c=b+len(e.want.splitlines())
        if a>=len(lines) or b>len(lines) or c>len(lines):continue
        if not lines[a].lstrip().startswith('>>> '):continue
        raw_prefix=''.join(lines[:b]);raw_want=''.join(lines[b:c])
        norm='\n'.join(x.expandtabs().lstrip() for x in raw_want.splitlines())
        goal='\n'.join(x.expandtabs().lstrip() for x in e.want.splitlines())
        strict=bool(e.want and not e.options and e.exc_msg is None and '...' not in e.want and '<BLANKLINE>' not in e.want and norm==goal and len(raw_want)>0)
        # Exclude raw source ambiguity: expected block physically present,
        # not a generated output. lstrip only used for consistency check—target
        # remains exact raw indentation/line endings in the model document.
        out.append(dict(source=e.source,want=e.want,strict=strict,prefix=raw_prefix,raw_want=raw_want,syntax=syntax(e.source) if strict else None))
    return out or None
def iter_docs(archive,kind,part='preflight'):
    # Do not even parse the sealed file contents during preflight.
    seen=set();stats=collections.Counter()
    with tarfile.open(archive,'r:gz') as tf:
        for m in sorted(tf.getmembers(),key=lambda m:m.name):
            if not m.isfile():continue
            path='/'.join(PurePosixPath(m.name).parts[1:]);p=PurePosixPath(path)
            if kind=='py':
                if p.suffix!='.py' or p.parts[0]!='sympy' or 'tests' in p.parts:continue
            else:
                if p.suffix not in ('.rst','.md') or p.parts[:2]!=('doc','src'):continue
            side=split(path)
            if (part=='preflight' and side=='sealed') or (part=='sealed' and side!='sealed'):continue
            raw=tf.extractfile(m).read();stats['files']+=1
            if kind=='py':
                try:root=ast.parse(raw)
                except (SyntaxError,ValueError):stats['parse_errors']+=1;continue
                texts=[(ast.get_docstring(n,clean=False),getattr(n,'lineno',1)) for n in ast.walk(root) if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
            else:
                try:texts=[(raw.decode('utf-8'),1)]
                except UnicodeDecodeError:stats['decode_errors']+=1;continue
            for txt,line in texts:
                if not txt or '>>> ' not in txt:continue
                b=txt.encode('utf-8',errors='surrogatepass');z=sha(b)
                if z in seen:stats['exact_doc_duplicate']+=1;continue
                rr=records(txt)
                if not rr:continue
                seen.add(z);stats['docs']+=1
                yield side,path,line,b,rr,stats
def preflight(archive,kind,export=None):
    groups=collections.defaultdict(list);count=collections.defaultdict(collections.Counter);data=collections.defaultdict(list)
    stats={}
    for side,path,line,b,rr,stat in iter_docs(archive,kind):
        stats=stat
        data[side].append(b);c=count[side];c['docs']+=1;c['bytes']+=len(b)
        for r in rr:
            c['examples']+=1;c['has_output']+=bool(r['want']);c['strict_output']+=r['strict'];s=r['syntax']
            if s:c['expression']+=1;c['operating_expr']+=bool(s['ops']);c['nested_expr']+=s['depth']>=2
            groups[side].append((path,line,r))
    train=groups['train'];dev=groups['diag'];A=collections.Counter();AO=collections.Counter();E=set();shapes=set();source=set();wants=set()
    for path,line,r in train:
        if not r['strict']:continue
        source.add(r['source']);wants.add(r['want'])
        if not (s:=r['syntax']):continue
        A.update(s['ops']);E.update(s['edges']);shapes.add(s['shape'])
        if s['depth']==1 and len(s['ops'])==1:AO[s['ops'][0]]+=1
    q=collections.Counter();ops=collections.Counter();edge=collections.Counter();docs=set()
    for path,line,r in dev:
        if not r['strict']:continue
        q['strict']+=1
        q['source_seen']+=r['source'] in source;q['want_seen']+=r['want'] in wants
        q['want_raw_in_prefix']+=r['raw_want'] in r['prefix']
        s=r['syntax']
        if not s or s['depth']<2:continue
        q['nested_expr']+=1
        if not all(A[x] for x in s['ops']):continue
        q['all_ops_seen']+=1
        if not all(AO[x] for x in s['ops']):continue
        q['all_ops_atomic_seen']+=1
        novel=set(s['edges'])-E
        if not novel:continue
        q['novel_nested_pair']+=1
        if s['shape'] in shapes or r['source'] in source:continue
        q['novel_shape_and_source']+=1
        if r['want'] in wants:continue
        q['also_novel_target']+=1
        if r['raw_want'] in r['prefix']:continue
        q['also_no_literal_prefix_target']+=1
        docs.add((path,line));ops.update(s['ops']);edge.update(novel)
    info=dict(kind=kind,archive_sha=sha(open(archive,'rb').read()),source_revision=REV,split='sha256(repo_relative_file)[0]>>6: 0 diag, 1 sealed, 2/3 train',file_stats=dict(stats),sides={k:{**v,'docs_digest':digest(data[k])} for k,v in count.items()},train_operator_types=len(A),train_atomic_operator_types=len(AO),train_nested_pair_types=len(E),diagnostic_cascade=dict(q),strict_ood_docs=len(docs),strict_ood_ops=len(ops),strict_ood_novel_pairs=len(edge),max_ood_operator_frequency=max(ops.values(),default=0),sealed_parsed=False)
    if export:
        # Export only raw bytes and separately hashes. Avoid third-party raw corpus
        # distribution: this file is scratch for the actual authorized model fit.
        for side in ('train','diag'):
            with open(export+'_'+side+'.json','w') as f:json.dump(dict(docs_base64=[base64.b64encode(x).decode() for x in data[side]]),f)
    return info
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('archive');a.add_argument('--kind',choices=['py','rst'],default='py');a.add_argument('--export-prefix')
    arg=a.parse_args();assert sha(open(arg.archive,'rb').read())==ARCH_SHA,'archive digest mismatch'
    print(json.dumps(preflight(arg.archive,arg.kind,arg.export_prefix),indent=2))
