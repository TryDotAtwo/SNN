"""Actual supported strongest old byte+STOP law for latent stack wrappers.

Underlying JML is used ONLY for decoded grammar/public Feature clock.
Predictive law/observations always go through actual complete old
JML1, ECF1/ECB1, RSP1 or correction-free RSG1 Reader, no weaker
substitution. Resource accounting respects suffix Reader.external
which rewrites its underlying LocalReader external field on _check.
"""
def jml(cp):
    if type(cp)is not bytes:raise ValueError("actual immutable old checkpoint")
    if cp.startswith(b"RSG1"):
        from global_ppm_suffix import Model
        return Model.read(cp).jml
    if cp.startswith(b"RSP1"):
        from shared_ppm_suffix import Model
        return Model.read(cp).jml
    from raw_graph_language import base_jml
    return base_jml(cp)

def local(old):
    from role_capture_local import LocalReader
    from causal_evidence_training import FixedReader
    from shared_ppm_suffix import Reader as SuffixReader
    if isinstance(old,LocalReader):return old
    if isinstance(old,FixedReader):return old.R
    if isinstance(old,SuffixReader):return old.B
    raise ValueError("actual supported old causal reader")

def identity(old):
    from role_capture_local import LocalReader
    from causal_evidence_training import FixedReader
    from shared_ppm_suffix import Reader as SuffixReader
    if isinstance(old,LocalReader):return old.cp
    if isinstance(old,(FixedReader,SuffixReader)):return old.M.wire()
    raise ValueError("actual supported old causal reader")

def adjust_external(old,delta,*,check=True):
    """Actual enclosing checkpoint storage accounting. For suffix
    wrapper update its authoritative external field, not only shadow.
    On admission failure rollback metadata before propagating refusal."""
    if type(delta)is not int:raise ValueError("actual external payload delta")
    from shared_ppm_suffix import Reader as SuffixReader
    B=local(old);R=B.R
    if isinstance(old,SuffixReader):
        a,b=old.external,R.external
        if a+delta<0:raise ValueError("actual nonnegative external payload")
        old.external=a+delta;R.external=old.external+old.X.named
        try:
            if check:old._check()
        except BaseException:old.external=a;R.external=b;raise
    else:
        a=R.external
        if a+delta<0:raise ValueError("actual nonnegative external payload")
        R.external=a+delta
        try:
            if check:R.ready()
        except BaseException:R.external=a;raise

def close(old):
    from shared_ppm_suffix import Reader as SuffixReader
    if isinstance(old,SuffixReader):old.close();return
    local(old).R.poison=True
    if hasattr(old,"valid"):old.valid=False

def bind(cp,L,outer,old=None):
    """Actual initial/borrowed same old reader. Caller verifies reset
    alignment for latent state construction; borrowed reader untouched
    on failed admission, new actual reader closed on failure."""
    borrowed=old is not None;added=False
    from role_capture_local import LocalReader
    from causal_evidence_training import FixedModel
    try:
        if old is None:
            if cp.startswith(b"JML1"):old=LocalReader(cp,L)
            elif cp.startswith((b"ECF1",b"ECB1")):old=FixedModel.read(cp).reader(L)
            elif cp.startswith(b"RSG1"):
                from global_ppm_suffix import Model,Reader
                old=Reader(Model.read(cp),L)
            elif cp.startswith(b"RSP1"):
                from shared_ppm_suffix import Model,Reader
                old=Reader(Model.read(cp),L)
            else:raise ValueError("actual supported strongest old law")
        B=local(old)
        if identity(old)!=cp or B.L is not L or B.R.prefix or not getattr(old,"valid",True):raise ValueError("actual matching complete old causal field boundary")
        adjust_external(old,outer);added=True
        return old,B
    except BaseException:
        if old is not None:
            if borrowed and added:adjust_external(old,-outer,check=False)
            elif not borrowed:close(old)
        raise

def rebase_model(M,new_old):
    """Actual stronger old-law replacement under SAME underlying JML
    feature provider. This intentionally changes predictive law (not
    semantic equality). Refit/recompute all source target moments
    against new old CP, no transfer of prior weaker likelihood claims.
    Preserve every decoded typed/key/content structural parameter."""
    if jml(M.old)!=jml(new_old):raise ValueError("different actual underlying grammar/provider; source replay required")
    from latent_stack_language import Model
    from latent_model_wrappers import replace_inner
    Z=Model(new_old,M.bank,M.features,M.reset,M.segment_limit,M.types,M.initial,M.prior,M.heads,M.ops,M.programs,M.rules,M.mode)
    return replace_inner(M,Z)
