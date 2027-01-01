"""Rebind actual typed latent inner numerical model while retaining
every decoded public schedule/content policy. Explicit model types,
not duck-typed constructor guesses or stripped physical code."""
def replace_inner(M,Z):
    from latent_stack_language import Model as LSP
    if isinstance(M,LSP):return Z
    from latent_stack_keyed import Model as LKP
    if isinstance(M,LKP):return LKP(Z,M.policy)
    from latent_stack_content import Model as LCP
    if isinstance(M,LCP):return LCP(replace_inner(M.base,Z),M.code,M.inherit,M.routers)
    raise ValueError('actual supported typed latent model wrapper')
