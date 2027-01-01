"""Portable shared role/ticket transduction of positive descriptor paths.

The actual source-derived atom dictionary and raw capture Chart are
owned by the caller. A path edge has intrinsic structural features
(kind, length, left/right distances, physical descriptor bytes, actual
namespace + declared causal integer context). No local atom ID, source
occurrence identity or outcome label enters control dispatch. Each
physical finite-state operation emits zero/multiple typed role labels
on an actual atom occurrence, and has a positive learned rational
conditional-path ticket. The same code across all captures/contexts.
Neutral one-state role0 emits every atom, leaves old code law exact.
Non-unit tickets define a new NORMALIZED CONDITIONAL parse law on an
already observed word, not by themselves a Kraft/raw generation law.

Source-only state split preserves all original path outputs/weights
under projection. New structural predicate/role/ticket edit is paid and
requires exact all-use raw objective. General Marked Chart x finite
state execution is in subspan_role_polynomial.py.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader,u,finish,index


def integer(x):
    if type(x)is not int or x<0:raise ValueError('actual finite structural role field')
    return x

@dataclass(frozen=True,order=True)
class Test:
    field:int
    op:int # 0 equality,1 <=,2 >=
    value:int
    def __post_init__(self):
        integer(self.field);integer(self.value)
        if type(self.op)is not int or self.op not in(0,1,2):raise ValueError('actual structural role comparison')
    def yes(self,x):
        y=x[self.field];return y==self.value if self.op==0 else y<=self.value if self.op==1 else y>=self.value
    def wire(self):return u(self.field)+bytes((self.op,))+u(self.value)
    @classmethod
    def read(cls,R):return cls(R.uint(),R.raw(1)[0],R.uint())

@dataclass(frozen=True)
class Action:
    next:int
    roles:tuple=(0,)
    ticket:F=F(1)
    def __post_init__(self):
        integer(self.next)
        if type(self.roles)is not tuple or self.roles!=tuple(sorted(set(self.roles)))or any(type(x)is not int or x<0 for x in self.roles)or type(self.ticket)is not int and not isinstance(self.ticket,F)or self.ticket<=0:raise ValueError('actual typed role outputs and positive conditional ticket')
        object.__setattr__(self,'ticket',F(self.ticket))
    def wire(self):return u(self.next)+u(len(self.roles))+b''.join(map(u,self.roles))+u(self.ticket.numerator)+u(self.ticket.denominator)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple(R.uint()for _ in range(R.uint())),F(R.uint(),R.uint()))

@dataclass(frozen=True)
class Rule:
    tests:tuple
    action:Action
    def __post_init__(self):
        if type(self.tests)is not tuple or not self.tests or any(not isinstance(t,Test)for t in self.tests)or self.tests!=tuple(sorted(set(self.tests)))or not isinstance(self.action,Action):raise ValueError('actual canonical role guard conjunction')
    def yes(self,x):return all(t.yes(x)for t in self.tests)
    def wire(self):return u(len(self.tests))+b''.join(t.wire()for t in self.tests)+self.action.wire()
    @classmethod
    def read(cls,R):return cls(tuple(Test.read(R)for _ in range(R.uint())),Action.read(R))

@dataclass(frozen=True)
class Row:
    default:Action
    rules:tuple=()
    def __post_init__(self):
        if not isinstance(self.default,Action)or type(self.rules)is not tuple or any(not isinstance(r,Rule)for r in self.rules)or len({r.tests for r in self.rules})!=len(self.rules):raise ValueError('actual ordered shared role operation row')
    def select(self,x,L=None):
        for j,r in enumerate(self.rules):
            if L is not None:L.charge(1+len(r.tests))
            if r.yes(x):return j,r.action
        return -1,self.default
    def at(self,j):return self.default if j==-1 else self.rules[index(j,len(self.rules))].action
    def replace(self,j,a):
        if j==-1:return Row(a,self.rules)
        i=index(j,len(self.rules));return Row(self.default,self.rules[:i]+(Rule(self.rules[i].tests,a),)+self.rules[i+1:])
    def wire(self):return self.default.wire()+u(len(self.rules))+b''.join(r.wire()for r in self.rules)
    @classmethod
    def read(cls,R):return cls(Action.read(R),tuple(Rule.read(R)for _ in range(R.uint())))

@dataclass(frozen=True)
class Model:
    context:int
    types:int # number of actual shared role labels
    rows:tuple
    def __post_init__(self):
        integer(self.context);integer(self.types)
        if not self.types or type(self.rows)is not tuple or not self.rows or any(not isinstance(r,Row)for r in self.rows):raise ValueError('actual complete role program')
        for r in self.rows:
            for q in (r.default,*(x.action for x in r.rules)):
                index(q.next,len(self.rows))
                for a in q.roles:index(a,self.types)
            for q in r.rules:
                for t in q.tests:index(t.field,6+self.context)
    @classmethod
    def neutral(cls,context=0):return cls(context,1,(Row(Action(0)),))
    def wire(self):return b'SRP1'+u(self.context)+u(self.types)+u(len(self.rows))+b''.join(r.wire()for r in self.rows)
    @classmethod
    def read(cls,w):
        R=Reader(w)
        if R.raw(4)!=b'SRP1':raise ValueError('actual shared subspan role code')
        M=cls(R.uint(),R.uint(),tuple(Row.read(R)for _ in range(R.uint())));finish(R,M.wire());return M
    def features(self,chart,a,b,atom,context=()):
        if len(context)!=self.context or any(type(x)is not int or x<0 for x in context):raise ValueError('actual declared causal role context')
        ns=integer(chart.ns);n=chart.n;d=b-a
        if not 0<=a<b<=n:raise ValueError('actual complete descriptor edge')
        if atom is None:c=1+len(u(d))+d;k=0
        else:c=chart.bank.cost[atom];k=1
        return(k,d,a,n-b,c,ns,*context)
    def action(self,slot):
        q,j=slot;return self.rows[index(q,len(self.rows))].at(j)
    def replace(self,slot,a,*,types=None):
        q,j=slot;index(q,len(self.rows));R=self.rows[:q]+(self.rows[q].replace(j,a),)+self.rows[q+1:]
        return Model(self.context,self.types if types is None else types,R)
    def weight(self,slot,t):
        a=self.action(slot)
        if type(t)is not int and not isinstance(t,F)or t<=0:raise ValueError('actual positive rational ticket multiplier')
        return self.replace(slot,Action(a.next,a.roles,a.ticket*t))
    def split(self,slot):
        """Exact neutral control state clone on one actual incoming
        physical action; output and ticket unchanged for every path.
        New state projects to actual old destination even on cycles.
        """
        q,j=slot;index(q,len(self.rows));a=self.action(slot);n=len(self.rows);R=self.rows+(self.rows[a.next],)
        R=R[:q]+(R[q].replace(j,Action(n,a.roles,a.ticket)),)+R[q+1:]
        return Model(self.context,self.types,R),n
    def rule(self,state,tests,a,*,position=0,types=None):
        """Actual finite structural predicate/action replacement.
        Insertion precedence is physical and all-use; no neutral claim
        unless selected actual action equals prior on entire domain.
        """
        q=index(state,len(self.rows));r=self.rows[q]
        if type(position)is not int or not 0<=position<=len(r.rules):raise ValueError('actual ordered role guard insertion')
        V=r.rules[:position]+(Rule(tuple(sorted(set(tests))),a),)+r.rules[position:]
        R=self.rows[:q]+(Row(r.default,V),)+self.rows[q+1:];return Model(self.context,self.types if types is None else types,R)
