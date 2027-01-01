"""Source-derived reusable identity/form renderer proposals and exact
conditional-form row quotient. No raw query generator or answer labels.

Consume actual COMPLETE observed donor projected factor tables. Record
every positive form with actual typed hole signature, existing anchored
Render wire, distinct physical donor/identity supports and declared
posterior witness weights. This is source proposal geometry, not evidence
that recombination or independent forms improve proper raw likelihood.
Architecture owner builds actual causal query/source output law.

For exact completed joint weight rows J(identity,form), normalized row
equality gives minimal deterministic class partition preserving the
conditional form law on the actual supported identities. Not a bound
on stochastic latent factorization or all unseen histories. Directed
uncertainty never silently licenses a merge. Full map/role/renderer CP
and compute must be priced separately.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from joint_latent_parse import Arithmetic,Refused
from latent_rule_provenance import Arena
from bayesian_marked_forest import guard
from identity_form_projection import FactorTable,Form
from soft_atom_code import Bank
from lsp_support_birth import _rational

@dataclass(frozen=True)
class FormOffer:
    form:Form
    renderer:object
    body:bytes # actual existing canonical Render.wire(G), local holes
    donor_support:int
    identity_support:int
    mass:tuple # exact/directed actual declared positive source measure

@dataclass(frozen=True)
class Class:
    signature:tuple
    identities:tuple
    forms:tuple # (Form, exact normalized F) on actual point law

class Catalog:
    def __init__(self,grammar,bank,role_wire,A,source_token,expected,*,measure="witness",owner_certified=False):
        if owner_certified is not True or not isinstance(bank,Bank)or not bank.valid or not isinstance(A,Arithmetic)or A.L is not bank.L or source_token is None or type(expected)is not int or expected<1 or type(role_wire)is not bytes or measure not in("witness","conditional"):raise ValueError("actual complete prior source form proposal owner")
        self.G=grammar;self.bank=bank;self.role_wire=role_wire;self.A=A;self.L=A.L;self.source=source_token;self.expected=expected;self.measure=measure;self.H=Arena(self.L);self.donors=set();self.rows={};self.forms={};self.inactive=0;self.valid=True;self.complete=False;self.selection=None
    def close(self):
        if self.valid:self.valid=False;self.complete=False;self.donors.clear();self.rows.clear();self.forms.clear();self.H.close();self.G=self.bank=None;self.role_wire=b"";self.selection=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def add(self,donor,T,ticket=F(1),*,t=F(1),owner_certified=False):
        """One actual distinct observed donor. A complete FactorTable
        never from a partial code-path/witness enumeration. Ticket is
        explicit actual donor weighting, not guessed prior. Fail-stop
        if any mutation refuses; no partial complete source claims."""
        if owner_certified is not True or not self.valid or self.complete or donor in self.donors or len(self.donors)>=self.expected or not isinstance(T,FactorTable)or not T.valid:raise ValueError("actual same donor/source/role complete form table")
        T.P.check()
        if T.P.C.bank is not self.bank or T.P.P.M.wire()!=self.role_wire:raise ValueError("actual same source dictionary/shared role program")
        if type(ticket)is not int and not isinstance(ticket,F)or ticket<=0 or type(t)is not int and not isinstance(t,F)or t<=0:raise ValueError("actual positive donor and selected role ticket")
        selection=(T.P.S.token,T.P.P.mark,F(t))
        if self.selection is not None and self.selection!=selection:raise ValueError("actual same declared selector/physical role ticket for source proposal rows")
        A=self.A;L=self.L
        try:
            self.selection=selection;self.H.add(1);self.donors.add(donor)
            if not T.Z:
                self.inactive+=1;return
            x=A.number(ticket)
            for z,p in (T.weights(t)if self.measure=="witness"else T.probabilities(t)):
                if p<=0:raise ArithmeticError("actual positive projected factor")
                f=z.form;k=(f.signature,z.identities);v=A.mul(x,A.number(p));D=self.rows.get(k)
                if D is None:self.H.add(2+len(z.identities));D={};self.rows[k]=D
                if f not in D:self.H.add(3);D[f]=v
                else:D[f]=A.add(D[f],v)
                R=self.forms.get(f)
                if R is None:
                    r=f.renderer();w=r.wire(self.G);self.H.add(5+len(w)+sum(len(q)+1 for q in f.gaps));R=[r,w,set(),set(),A.zero];self.forms[f]=R
                if donor not in R[2]:self.H.add(1);R[2].add(donor)
                if z.identities not in R[3]:self.H.add(1+len(z.identities));R[3].add(z.identities)
                R[4]=A.add(R[4],v);L.charge()
        except BaseException:self.close();raise
    def seal(self):
        if not self.valid or self.complete or len(self.donors)!=self.expected:raise ValueError("actual complete observed donor proposal extent")
        self.complete=True
    def check(self):
        if not self.valid or not self.complete or not self.bank.valid:raise ValueError("actual complete live form proposal catalog")
    def offers(self):
        self.check()
        for f,(r,w,D,I,p)in self.forms.items():yield FormOffer(f,r,w,len(D),len(I),p)
    def geometry(self):
        self.check();D={};H=Arena(self.L)
        try:
          for (s,I),R in self.rows.items():
            Q=D.get(s)
            if Q is None:H.add(3);Q=[0,0,set()];D[s]=Q
            Q[0]+=1;Q[1]+=len(R)
            for f in R:
                self.L.charge()
                if f not in Q[2]:H.add(1);Q[2].add(f)
          return dict(donors=len(self.donors),inactive=self.inactive,forms=len(self.forms),shared_across_donors=sum(len(x[2])>1 for x in self.forms.values()),shared_across_identities=sum(len(x[3])>1 for x in self.forms.values()),identity_rows=len(self.rows),actual_positive_pairs=sum(q[1]for q in D.values()),compatible_cartesian_pairs=sum(q[0]*len(q[2])for q in D.values()),scope="factor pairs not distinct novel rendered raw words; source proposal only",named=self.L.receipt())
        finally:H.close()
    def quotient(self):
        """Exact minimal deterministic conditional-form class
        partition on actual positive supported identity rows. If any
        interval unresolved, refuse comparison rather than guessing."""
        self.check();L=self.L;H=Arena(L);D={};B=Arithmetic(L)
        try:
            for (s,i),R in self.rows.items():
                if any(a!=b for a,b in R.values()):raise Refused("actual directed form rows do not certify exact equality")
                V=tuple(sorted(((f,B.number(_rational(p[0],L)))for f,p in R.items()),key=lambda z:z[0].gaps));total=B.sum(p for f,p in V)
                if total[0]<=0:raise ArithmeticError("actual positive supported identity form law")
                Q=tuple((f,B.div(p,total)[0])for f,p in V);L.charge(len(Q))
                k=(s,Q)
                if k not in D:H.add(2+len(Q));D[k]=[]
                H.add(1+len(i));D[k].append(i)
            return tuple(Class(s,tuple(sorted(I)),Q)for (s,Q),I in D.items())
        finally:H.close()

