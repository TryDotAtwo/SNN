"""External structural support audit of pinned SymPy raw TRAIN only.
AST/doctest parse, NEVER execute examples. No model fit or output validation.
Actual acquired native operator spellings are checked structurally only.
"""
import ast,doctest,base64,json,hashlib,time
from collections import Counter,defaultdict
from pathlib import Path
import re
from learned_native_fst import Native,LEX
PATH='critic_traces.dIJH4S/sympy_docstrings_train.json'
DIGEST='ebc2e21a3d9f2abe08ea22b908facd7e386de6d905ec59073f31564a5dacfa5a'
# Two native operation-source spellings from frozen CPs, not output evaluator.
P=bytes.fromhex('4e465452012b013d013c3efad4014e464d314d07f6bf0cef07d906ba04b704c3058c04e902df02f0013caf1602002088418a39283110c420c51c949a0a6290620e4acd3131483107a5e61e1ba4988352730f3252e641a9b907a32ae6a0d4dc83513273506aeec128273b2835f760949332949a7b30ca492b4b8a31c618638ca9cb8218a4b083925a410c520c638c31260629e6a0c41c138314c3506ae19d418a392881ec1823c51cc4107b30b2c20e4a803d1825330c25905f666cb28352760fb23c294309b80ba39c6cb104dc83914dc62c038c31c618638ce5cbc420c53084180b')
Q=bytes.fromhex('4e465452012d013d003ec2d4014e464d314d0fe69a09db058b05d602a903d003b602a101a402a9013684110200c0563a6584cf311b70aa74ca085f0922305be9941132314460a95223231b6488c06ca5533252c81001a44aa72aa6902102b09532734c214304905038e898428608c03294d031850c11164b4c31c618638cb1cb1862a930c1805a095153c87801b0c4123a861126185b612574582143b0c0c24a8cb14218134384c5103385b04186088ba1630a23800c115642c7b0c20a1922acc41833cc1432445889b1c38e2964888018438c31c618638c19c618638c31c61863')

def strict(e):
    return bool(e.want.strip()) and not e.options and e.exc_msg is None and '...' not in e.want and '<BLANKLINE>' not in e.want

def nontrivial(expr):
    return isinstance(expr,(ast.BinOp,ast.UnaryOp,ast.Call,ast.Compare,ast.BoolOp,ast.Subscript,ast.Attribute,ast.IfExp))

def run():
    start=time.perf_counter();raw=json.load(open(PATH,'r'))['docs_base64'];D=[base64.b64decode(x) for x in raw]
    h=hashlib.sha256()
    for d in D:h.update(len(d).to_bytes(8,'little'));h.update(d)
    assert len(D)==2022 and sum(map(len,D))==2153985 and h.hexdigest()==DIGEST
    pp=Native.load(P);qq=Native.load(Q)
    assert pp.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    assert qq.wire_sha256=='01c6e54531b8da08eb7973065ea27c53cce0fd2f3e9195f29e86aa228ac2e1d4'
    # AST operator IDs used only to identify actual token spelling in
    # declared Python syntax. No arithmetic result assumed or executed.
    token={ast.Add:b'+',ast.Sub:b'-'}
    ops={p.op:p for p in (pp,qq)}
    C=Counter();docs=Counter();binding_types=Counter();repeat_types=Counter();examples=doctest.DocTestParser()
    all_bindings={};uses=defaultdict(list);strict_hidden_uses=defaultdict(list)
    supported_hidden=set();supported_target_use=defaultdict(list)
    for di,d in enumerate(D):
        try:E=examples.get_examples(d.decode('utf-8','surrogatepass'))
        except (ValueError,UnicodeError):C['parser_failure_docs']+=1;continue
        C['examples']+=len(E);env={};known={};graph={};nextid=0;docflags=set()
        def node(op=None,children=(),literal=None):
            nonlocal nextid
            k=nextid;nextid+=1;graph[k]=(op,tuple(children),literal);return k
        def expression(src,x):
            if isinstance(x,ast.Name):return known.get(x.id)
            if isinstance(x,ast.Constant):
                z=ast.get_source_segment(src,x)
                if z is not None:
                    try:r=z.encode('ascii')
                    except UnicodeError:return None
                    if LEX.fullmatch(r):return node(literal=r)
                return None
            if isinstance(x,ast.BinOp):
                op=token.get(type(x.op))
                if op not in ops:return None
                a=expression(src,x.left);b=expression(src,x.right)
                return node(op,(a,b)) if a is not None and b is not None else None
            return None
        def ancestors(root):
            seen=set();edges=Counter()
            def visit(i):
                if i in seen:return
                seen.add(i)
                for j in graph[i][1]:edges[j]+=1;visit(j)
            visit(root);return seen,edges
        def compatible(ids):
            for i in ids:
                op,ch,lit=graph[i]
                if op is None:continue
                p=ops[op]
                for flag,a,b in ((8,ch[0],ch[1]),(16,ch[1],ch[0])):
                    if p.orientation&flag and a!=b:
                        la,lb=graph[a][2],graph[b][2]
                        if lb is None or la is None or len(la)<len(lb):return False
            # Both frozen providers generate/read each variable reversed.
            return all(not graph[i][0] or ops[graph[i][0]].orientation&7==7 for i in ids)
        for ei,e in enumerate(E):
            try:A=ast.parse(e.source)
            except (SyntaxError,ValueError):C['ast_failure_examples']+=1;continue
            if len(A.body)!=1:
                # Don't infer provenance across arbitrary control flow.
                if any(isinstance(x,(ast.Name,ast.arg)) and (isinstance(x,ast.arg) or isinstance(x.ctx,ast.Store)) for x in ast.walk(A)):
                    env.clear();known.clear()
                continue
            s=A.body[0]
            if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name):
                name=s.targets[0].id;x=s.value;k=(di,ei,name);C['simple_assignments']+=1
                # Evaluate syntax graph using PRE-assignment bindings.
                g=expression(e.source,x)
                env.pop(name,None);known.pop(name,None)
                if not e.want.strip() and not e.options and e.exc_msg is None and nontrivial(x):
                    all_bindings[k]=dict(kind=type(x).__name__,directly_echoed=False);env[name]=k
                    C['hidden_nontrivial_binding_versions']+=1;binding_types[type(x).__name__]+=1
                    if g is not None and graph[g][0] is not None:
                        supported_hidden.add((di,g));C['hidden_supported_native_binding_versions']+=1;docflags.add('supported_hidden_binding')
                if g is not None and not e.want.strip() and not e.options and e.exc_msg is None:known[name]=g
                continue
            if isinstance(s,ast.Expr) and strict(e):
                C['strict_observed_expressions']+=1;x=s.value
                loads=Counter(a.id for a in ast.walk(x) if isinstance(a,ast.Name) and isinstance(a.ctx,ast.Load))
                for name,n in loads.items():
                    if name in env:
                        k=env[name];uses[k].append((ei,n))
                        if not all_bindings[k]['directly_echoed']:
                            strict_hidden_uses[k].append((ei,n))
                            if n>=2:
                                C['repeated_load_groups_before_direct_echo']+=1;repeat_types[all_bindings[k]['kind']]+=1;docflags.add('repeated_hidden_binding')
                if any(name in env for name in loads):C['observed_expression_uses_bound_name']+=1
                if any(name in env and n>=2 and not all_bindings[env[name]]['directly_echoed'] for name,n in loads.items()):
                    C['observed_expression_repeated_hidden_binding']+=1
                # Supported numeric result alphabet only, no comparison
                # against any known/learned operation result.
                try:target=e.want.strip().encode('ascii')
                except UnicodeError:target=b''
                if target and LEX.fullmatch(target):
                    C['strict_numeric_output_expressions']+=1;g=expression(e.source,x)
                    if g is not None and graph[g][0] is not None:
                        C['supported_native_numeric_output_expression']+=1;ids,edge=ancestors(g)
                        H={i for i in ids if (di,i) in supported_hidden}
                        if H:
                            C['supported_output_uses_hidden_native_binding']+=1
                            for i in H:supported_target_use[di,i].append(ei)
                        shared={i for i in H if edge[i]>=2}
                        if shared:
                            C['supported_output_shared_hidden_native_alias']+=1;docflags.add('supported_shared_native_alias')
                            C['shared_hidden_alias_distinct_in_output']+=len(shared)
                            if compatible(ids):C['supported_output_shared_alias_sync_compatible']+=1
                # An explicit direct echo reveals the previous target
                # value for future use. No inference that all other
                # observed expressions hide it; report structural only.
                if isinstance(x,ast.Name):
                    if x.id in env:all_bindings[env[x.id]]['directly_echoed']=True
                    if x.id in known:supported_hidden.discard((di,known[x.id]))
                continue
            # Conservatively invalidate writes in other statement forms.
            stores={a.id for a in ast.walk(s) if isinstance(a,ast.Name) and isinstance(a.ctx,(ast.Store,ast.Del))}
            if isinstance(s,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Import,ast.ImportFrom,ast.For,ast.While,ast.With,ast.Try,ast.If)):
                env.clear();known.clear()
            else:
                for x in stores:env.pop(x,None);known.pop(x,None)
        docs.update(docflags)
    report=Counter()
    for k,D0 in uses.items():
        report['binding_versions_with_observed_use']+=1
        if len(D0)>=2:report['binding_versions_multiple_observed_expressions']+=1
        if sum(n for i,n in D0)>=2:report['binding_versions_multiple_observed_loads']+=1
    for k,D0 in strict_hidden_uses.items():
        report['hidden_bindings_used_before_direct_echo']+=1
        if len(D0)>=2:report['hidden_bindings_multiple_observed_expressions_before_echo']+=1
        if sum(n for i,n in D0)>=2:report['hidden_bindings_multiple_observed_loads_before_echo']+=1
    for k,D0 in supported_target_use.items():
        report['supported_hidden_binding_versions_used_in_numeric_output']+=1
        if len(set(D0))>=2:report['supported_hidden_binding_versions_multiple_numeric_outputs']+=1
    return dict(source=dict(path=PATH,digest=h.hexdigest(),docs=len(D),bytes=sum(map(len,D))),cp=[pp.wire_sha256,qq.wire_sha256],
        counts=dict(C),document_support=dict(docs),binding_expression_types=dict(binding_types),
        repeated_binding_types=dict(repeat_types),binding_use_counts=dict(report),wall_s=time.perf_counter()-start,
        scope='External AST/doctest structural preflight on exact pinned public SymPy TRAIN (not diagnostic/SEALED). No code execution, arithmetic verification, model likelihood or fitting. General binding counts are lexical same version before direct echo, not semantic identity (mutation/reflection/other observations possible); strict numeric subset raw literal spellings and frozen operator token support only.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
