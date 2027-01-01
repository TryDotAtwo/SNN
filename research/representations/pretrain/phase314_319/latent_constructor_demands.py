"""Compatible actual constructor/row source demand acquisition.

A global same-state strongest pair can have different constructors,
and therefore provides no useful code collision. Instead aggregate
actual pre-emission residual evidence by *same actual physical
constructor/input row*, and by its observed public content argument
vector. Opposing groups have distinct vectors but one common actual
physical op/latent input tuple, hence are immediately compatible
witnesses for content routing. Grouped source fit is a proposal
contrast, never a proof of gain or of all-use separation.

The producer chart is exact actual last constructor use. A second
native option chooses the origin of a live typed saved block: push
starts a new block; a replace carries the first compatible consumed
block of the same output type, or starts a new origin if none. This
collects all noncontiguous actual emissions owned by this candidate
saved coordinate, without counting each occurrence more than once.
The eventual operation bank must have the corresponding actual
transport/reset semantics and independently replay them.
"""
from array import array
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_source_residual import demand_chart


def constructor_demands(packet,D,M,reference_colors,*,interpretation=None,mode='producer',owner_certified=False):
    """Complete same source term DAG, actual deterministic current
    model and fitted reference packet. Optional actual owner-supplied
    Interpretation avoids repeated semantic term evaluation. Source
    geometry grouping uses no observed future label in deployment.
    """
    from latent_content_terms import check,interpret
    import sys
    P=packet.P
    if owner_certified is not True or packet.cp!=M.wire() or packet.reference_colors!=reference_colors or not D.valid or not D.sealed or D.events is None or D.n!=P.N or D.source_token!=P.source_token or D.old_token!=P.old_token or mode not in ('producer','lifetime','copy_origin') or sys.byteorder!='little':raise ValueError('actual complete compatible reference/source constructor binding')
    check(D,M);H=Arena(D.L)
    try:
        I=interpret(D,M)if interpretation is None else interpretation
        if len(I.colors)!=len(D.terms)or len(I.calls)!=len(D.terms)or len(I.labels)!=len(D.public):raise ValueError('actual complete source interpretation')
        # Caller owns externally retained I. Otherwise count it while
        # this chart uses it; owner interpret internally names scratch.
        if interpretation is None:H.add(len(I.labels)+len(I.colors)+sum(1 if x is None else 3+len(x[1])for x in I.calls))
        O=[];n=0
        for t in M.types:O.append(n);n+=t.dim
        from collections import defaultdict
        if mode!='producer':
            H.add(len(D.terms));origin=[]
            for j,t in enumerate(D.terms):
                D.W.charge(1+len(t.args),kind='actual typed saved-coordinate origin')
                q=j
                if t.op>=0:
                    o=M.ops[t.op]
                    if mode=='copy_origin' or not o.mode:
                        q=next((origin[k]for k in t.args if D.terms[k].type==t.type),j)
                origin.append(q)
        else:origin=None
        C=memoryview(reference_colors).cast('I');B=array('I')
        if B.itemsize!=4:raise Refused('actual uint32 source constructor incidence')
        H.add(P.N)
        R={};G={};S=[];A=[]
        for i,t in enumerate(D.events):
            D.W.charge(1,kind='actual compatible constructor source incidence')
            # Check the complete actual reference color map, even
            # when selecting an earlier owner constructor.
            if not 0<=t<len(D.terms)or C[i]!=O[D.terms[t].type]+I.colors[t]:raise ValueError('actual same fitted reference term interpretation')
            j=t if origin is None else origin[t];x=D.terms[j];call=I.calls[j]
            # Same structural op and actual physical typed input
            # arguments. Current emission color is additionally held
            # fixed (important for nonunit reference state carrier).
            if x.op<0:
                r=(x.type,-1,int(C[i]))
            else:
                if call is None or len(call[1])!=len(x.args)or call[2]!=I.colors[j]:raise ValueError('actual source physical constructor row')
                r=(x.type,x.op,call[0],call[1],call[2],int(C[i]))
            q=R.get(r)
            if q is None:H.add(4+len(x.args));q=len(R);R[r]=q
            k=(q,x.content);g=G.get(k)
            if g is None:
                if len(G)>=1<<32:raise Refused('actual source constructor group index width')
                H.add(5+len(x.content));g=len(G);G[k]=g;S.append(q);A.append(j)
            B.append(g)
        D.W.charge(P.N,kind='actual complete constructor group packet')
        H.add(P.N);Q=demand_chart(packet,B.tobytes(),reference_colors,scope=S,representative=A,owner_certified=True)
        # Returned proposal receipt belongs to caller. No raw public
        # content values or source descriptors serialized in CP.
        return dict(demands=Q,groups=len(G),scopes=len(R),mode=mode,events=P.N,complete=True)
    finally:H.close()
