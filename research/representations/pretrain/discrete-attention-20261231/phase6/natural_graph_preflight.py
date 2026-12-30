"""Train-only causal lexical graph support, no fitting using answer positions."""
import base64,json,collections,math,time
from lexical_edges import closed,edges
def compatible(w,v,mode):
    return w==v if mode=='exact' else (w in v or v in w)
def union_components(es):
    p={}
    def find(x):
        if x not in p:p[x]=x
        while p[x]!=x:p[x]=p[p[x]];x=p[x]
        return x
    for _,u,r,v in es:
        x,y=find(u),find(v);p[x]=y
    return {v:find(v) for v in p}
def audit(ds,m,modes=('exact','substring'),compat=compatible,edgefunc=edges):
    allrows=collections.Counter();answer=collections.Counter();conn=collections.Counter()
    samples=0;t=time.perf_counter()
    for d in ds:
        spans=list(closed(d,m['mask']));es=list(edgefunc(m,d))
        # Answer offset only used as external exploratory diagnostic after source definitions.
        # All raw prefix boundaries independently counted; no answer location supplied to model.
        ans=d.rfind(b'\n',0,len(d)-1)+1
        j=0;prev=[]
        for k in range(1,len(spans)):
            start=spans[k][0];u,v=spans[k-1][1],spans[k][1]
            while j<len(es) and es[j][0]<spans[k-1][0]:
                prev.append(es[j]);j+=1
            C=union_components(prev);z=start==ans
            for mode in modes:
                left=[x for x in C if compat(u,x,mode)];right=[x for x in C if compat(v,x,mode)]
                pairs=sum(C[x]==C[y] and x!=y for x in left for y in right)
                # Require distinct semantic endpoints. Count possible multiple pairs without selecting by truth.
                for box in [allrows]+([answer] if z else []):
                    box[mode+'_rows']+=1;box[mode+'_both']+=bool(left and right);box[mode+'_connected']+=pairs>0;box[mode+'_pairs']+=pairs
                    box[mode+'_ambig']+=pairs>1
                if z:conn[mode+'_connections_by_count_'+str(pairs)]+=1
            samples+=1
    return dict(raw_docs=len(ds),total_prefix_rows=samples,all_rows=dict(allrows),external_answer_boundary=dict(answer),answer_connection_counts=dict(conn),wall=time.perf_counter()-t)
if __name__=='__main__':
    import sys
    ds=[base64.b64decode(x) for x in json.load(open(sys.argv[1]))['docs_base64']]
    graph=json.load(open(sys.argv[2]))
    if len(sys.argv)>3:
        from affix_edges import dec,applyrule
        M=json.load(open(sys.argv[3]));rules=[dec(r) for r,_ in M['layers']]
        def compat(w,v,mode):
            if mode!='affix':return compatible(w,v,mode)
            return w==v or any(applyrule(r,w)==v or applyrule(r,v)==w for r in rules)
        ans=audit(ds,graph,('exact','substring','affix'),compat)
    else:ans=audit(ds,graph)
    print(json.dumps(ans,indent=2))
