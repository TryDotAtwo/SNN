"""Ordinary reusable whole-law conditioner chooses exact direct, exact
rejection, exact resumable lazy sampler, or explicitly allowed bounded
approximation by declared consumer and resource contracts. No target filters.
"""
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_regular_sample_20261231 as S
import pretrain_native_fresh_lexical_20261231 as L

class Prepared:
    def __init__(self,source,dfa,min_bytes=0,max_bytes=None,type_fn=None,
                 max_product_states=None,max_product_edges=None,max_scc=None,max_factor_records=None,max_solve_ops=None,
                 samples=1,need_exact_law=False,max_expected_attempts=None,max_expected_decisions=None,
                 arith_price=None,draw_price=None,epsilon=None,max_bound_sweeps=0,max_potential_bits=None,max_attempts=None):
        self.source=source;self.dfa=dfa;self.min_bytes=min_bytes;self.max_bytes=max_bytes
        self.max_scc=max_scc;self.max_factor_records=max_factor_records;self.max_solve_ops=max_solve_ops
        self.max_expected_decisions=max_expected_decisions;self.samples=samples;self.max_attempts=max_attempts
        self.epsilon=epsilon;self.need_exact_law=need_exact_law;self.direct=None;self.G=None;self.bounds=None;self.info={};self.check=None
        self.plan_args=dict(samples=samples,need_exact_law=need_exact_law,max_scc=max_scc,max_factor_records=max_factor_records,max_solve_ops=max_solve_ops,
                            max_expected_attempts=max_expected_attempts,max_expected_decisions=max_expected_decisions,
                            arith_price=arith_price,draw_price=draw_price,epsilon=epsilon)
        t=perf_counter()
        try:G,meta=C.product(source,dfa,min_bytes,max_bytes,type_fn,max_product_states,max_product_edges)
        except L.Limit as e:
            self.info['failed_product']=dict(reason=str(e),seconds=perf_counter()-t)
            # Exact uncompiled rejection doesn't need a graph; unknown Z
            # means expected-resource certificate unavailable, finite cap
            # at completed attempts required. Never call cap a zero mass.
            ok=not need_exact_law and max_attempts is not None and max_expected_attempts is None and max_expected_decisions is None
            self.plan=dict(chosen='uncompiled_rejection' if ok else 'unresolved_product',reason=str(e),acceptance_unknown=True)
            self.info['prepare_seconds']=perf_counter()-t;return
        self.info['product']=meta
        if not G.n:
            self.G=G;self.plan=dict(chosen='impossible',reason='no reachable productive accepting path');self.info['prepare_seconds']=perf_counter()-t;return
        # Initial marked partition fixes an exact necessary merge condition.
        # If every type/STOP signature distinct, no refinement can merge.
        if len(set(zip(G.types,G.stop)))==G.n:
            self.info['quotient']=dict(skipped='all initial type/STOP signatures distinct',states=G.n)
        else:
            G,q=C.quotient(G);self.info['quotient']=q
        self.G=G;self.bounds=S.Bounds(G,keep_layers=epsilon is not None)
        if type(max_bound_sweeps) is not int or max_bound_sweeps<0:raise ValueError('bound sweep budget')
        def plan():return S.price_plan(G,self.bounds,**self.plan_args)
        self.plan=plan()
        # Probe only when further acceptance/visit bounds can change
        # resource/tariff choice, with explicit sweep and bit budget.
        while self.bounds.k<max_bound_sweeps:
            mode=self.plan['chosen']
            if mode in ('direct','direct_check_budget','unresolved_exact_law','impossible','truncated_approx'):break
            if mode=='rejection':
                if not self.plan.get('direct_admitted') or arith_price is None:break
                lo,hi=self.bounds.accept()
                if lo and samples*C.frac(draw_price)*(1-lo)/lo<=C.frac(arith_price)*self.plan['direct_build_ops_upper']:break
            try:self.bounds.step(max_potential_bits)
            except L.Limit as e:self.info['bound_cap']=str(e);break
            self.plan=plan()
        self.info['bounds']=self.bounds.stats();self.info['prepare_seconds']=perf_counter()-t
    def _compile(self):
        if self.direct is None:
            if not self.plan.get('direct_admitted'):raise L.Limit('direct compiler not admitted')
            self.direct=C.Direct(self.G,self.max_scc,self.max_factor_records)
        return self.direct
    def cursor(self,reverse=False):
        H=self._compile()
        if reverse:
            S0,meta=C.reverse_source(H.source,self.max_scc,self.max_factor_records);self.info['reverse_factors']=meta
        else:S0=H.source
        return C.Cursor(S0,self.max_scc,self.max_factor_records)
    def sample(self,rng,max_lazy_sweeps=None,max_lazy_bits=None,max_lazy_decisions=None,max_potential_bits=None,resume=None,exact_fallback=True):
        mode=self.plan['chosen'];start=perf_counter()
        if mode=='impossible':return dict(status='impossible',word=None)
        if mode.startswith('unresolved'):return dict(status='unresolved',word=None,reason=self.plan['reason'])
        if mode=='uncompiled_rejection':
            z=S.uncompiled_rejection(self.source,self.dfa,rng,self.max_attempts,self.min_bytes,self.max_bytes)
            return z|dict(seconds=perf_counter()-start,method=mode)
        if mode.startswith('direct'):
            if (mode=='direct' and self.max_expected_decisions is not None and
                    not self.plan.get('direct_sampling_budget_certified')):
                return dict(status='unresolved',word=None,reason='exact-law plan does not certify additional sampling budget')
            try:H=self._compile()
            except L.Limit as e:return dict(status='unresolved',word=None,reason=str(e))
            if mode=='direct_check_budget':
                if self.check is None:self.check=H.expected()
                if self.samples*self.check['direct_decisions']>C.frac(self.max_expected_decisions):
                    return dict(status='unresolved',word=None,reason='exact direct latent decision expectation exceeds declared budget',expectation=self.check)
            z=S.raw_draw(H.source,rng);assert z['status']=='accepted'
        elif mode=='rejection':
            z=S.rejection(self.G,rng,self.max_attempts)
            if z['status']=='unresolved' and exact_fallback and self.plan.get('direct_admitted'):
                # Independent exact fallback after whole failed attempts.
                # No ambiguity resample within an individual categorical.
                try:H=self._compile()
                except L.Limit as e:z['failed_fallback']=str(e)
                else:
                    x=S.raw_draw(H.source,rng);assert x['status']=='accepted'
                    z=x|dict(attempts=z['attempts'],decisions=x['decisions']+z['decisions'],bits=x['bits']+z['bits'],
                             emitted_bytes=x['emitted_bytes']+z['emitted_bytes'],fallback=True)
            if self.max_attempts is not None:
                lo,_=self.bounds.accept();z['unresolved_probability_upper_without_fallback']=(1-lo)**self.max_attempts
        elif mode=='truncated_approx':
            z=S.truncated(self.G,self.bounds,rng,self.epsilon)
        else:
            obj=resume or S.Lazy(self.G,self.bounds)
            if obj.G is not self.G:raise ValueError('resume graph')
            z=obj.run(rng,max_lazy_sweeps,max_lazy_bits,max_lazy_decisions,exact_fallback and self.plan.get('direct_admitted',False),
                      self.max_scc,self.max_factor_records,max_potential_bits)
            if z['status']=='unresolved':z['resume']=obj
            # With an expected budget not yet certified, lazy completion
            # alone is not a proof of expected resource compliance.
            if self.max_expected_decisions is not None:z['expected_decision_budget_certified']=False
        return z|dict(method=mode,seconds=perf_counter()-start)
    def report(self):
        return self.info|dict(plan=self.plan,direct=None if self.direct is None else self.direct.report(),
                              current_bound_stats=None if self.bounds is None else self.bounds.stats())
