# SPDX-License-Identifier: Apache-2.0
"""Closed-form supervised decoders. All selection uses only the supplied training side."""
import time
import numpy as np


def gram_basis(g):
    values, vec=np.linalg.eigh(g)
    keep=values>np.finfo(values.dtype).eps*len(values)*max(0.,values[-1])
    return values[keep],vec[:,keep]


def loo(U,s,y):
    # For each nonzero eigenmode include the ridge at its half-gain point.
    # The last choice is the intercept-only model. An interpolating alpha=0
    # cannot use this shortcut if any leverage is one.
    n=len(y)
    mean=y.mean(axis=0)
    yc=y-mean
    alpha=np.r_[s,np.inf]
    h=s[:,None]/(s[:,None]+alpha[None,:])
    denom=1-1/n-(U*U)@h
    floor=np.finfo('d').eps*max(n,len(s))
    denom[:,(denom<=floor).any(axis=0)]=np.nan
    loss=np.zeros(len(alpha))
    vd=U.T@yc
    for c in range(y.shape[1]):
        residual=yc[:,c,None]-U@(vd[:,c,None]*h)
        loss+=np.square(residual/denom).mean(axis=0)
    chosen=int(np.nanargmin(loss))
    return float(alpha[chosen]),float(loss[chosen]),vd


def linear(x,y):
    x=np.asarray(x,dtype='d')
    m=x.mean(axis=0)
    a=x-m
    if len(a)<=a.shape[1]:
        s,u=gram_basis(a@a.T)
        al,loss,vd=loo(u,s,y)
        w=a.T@(u@(vd/(s+al)[:,None]))
    else:
        s,v=gram_basis(a.T@a)
        u=(a@v)/np.sqrt(s)
        al,loss,vd=loo(u,s,y)
        w=v@((np.sqrt(s)/(s+al))[:,None]*vd)
    b=y.mean(axis=0)-m@w
    return (w,b),dict(loo=loss,alpha=al if np.isfinite(al) else None,
                      rank=len(s),trainable=w.size+b.size)


def square(x):
    return np.einsum('ij,ij->i',x,x)


def rbf(x,y):
    x=np.ascontiguousarray(x,dtype='d')
    q=square(x)
    k=q[:,None]+q[None,:]-2*(x@x.T)
    med=float(np.median(k[np.triu_indices(len(k),1)]))
    if med<=0:
        positive=k[k>0]
        med=float(np.median(positive)) if positive.size else 1.
    np.maximum(k,0,out=k)
    np.exp(k*(-1/med),out=k)
    km=k.mean(0); gm=km.mean()
    k-=km[None,:]; k-=km[:,None]; k+=gm
    s,u=gram_basis(k)
    al,loss,vd=loo(u,s,y)
    w=u@(vd/(s+al)[:,None])
    bias=y.mean(axis=0)-km@w
    return (x,q,med,w,bias),dict(loo=loss,alpha=al if np.isfinite(al) else None,
                                  rank=len(s),median=med,trainable=w.size+bias.size)


def predict(x,model):
    x=np.asarray(x,dtype='d')
    if len(model)==2: return x@model[0]+model[1]
    train,q,med,w,b=model
    dist=square(x)[:,None]+q[None,:]-2*(x@train.T)
    return np.exp(-np.maximum(dist,0)/med)@w+b


def compact(x,mode):
    if mode=='level': return x
    if mode=='delta': return np.column_stack([x,np.diff(x,axis=1)])
    if mode=='spectrum': return np.abs(np.fft.rfft(x,axis=1,norm='ortho'))
    if mode=='joint':
        return np.column_stack([x,np.abs(np.fft.rfft(x,axis=1,norm='ortho'))])
    raise ValueError(mode)


def probability(logits):
    a=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)


def score(target,logits=None,p=None):
    if p is None: p=probability(logits)
    answer=p.argmax(axis=1)
    return dict(correct=int((answer==target).sum()),total=len(target),
                pred=answer.tolist(),ties=int(((p==p.max(axis=1,keepdims=True)).sum(1)>1).sum()),
                brier=float((square(p)-2*p[np.arange(len(p)),target]+1).mean()),
                wrong_mass=float((p.max(1)*(answer!=target)).mean()))


def ensemble(target, logits):
    logits=np.asarray(logits)
    members=probability(logits)
    avg=members.mean(axis=0)
    wrong=logits.argmax(axis=2)!=target
    vote=np.eye(logits.shape[-1])[logits.argmax(axis=2)].mean(axis=0)
    return dict(arithmetic=score(target,p=avg),geometric=score(target,logits.mean(axis=0)),
        vote=score(target,p=vote),all_wrong=int(wrong.all(axis=0).sum()),
        all_right=int((~wrong).all(axis=0).sum()),
        # Counts in the diagonal are individual errors.
        joint_wrong=(wrong.astype(int)@wrong.astype(int).T).tolist(),
        disagreement=float(np.square(members-avg).sum(axis=2).mean()))


def fit_score(x,labels,n,kernel=False):
    y=np.eye(int(labels[:n].max())+1)[labels[:n]]
    fit=rbf if kernel else linear
    start=time.perf_counter()
    model,stats=fit(x[:n],y)
    stats['fit_s']=time.perf_counter()-start
    start=time.perf_counter()
    logits=predict(x[n:],model)
    elapsed=time.perf_counter()-start
    stats.update(score(labels[n:],logits))
    stats.update(predict_batch_s=elapsed,bytes=sum(np.asarray(p).nbytes for p in model))
    return model,stats,logits
