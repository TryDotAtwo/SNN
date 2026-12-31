"""Evaluator-only parser for official Decimal test traces, no operation execution.
No model imports and no corpus I/O. See dtfile.html (v2.44 format; archive v2.62).
Do NOT supply the outputs of this module to a learner or model's activation.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Token:
    start: int
    end: int
    value: bytes
    quoted: bool
@dataclass(frozen=True)
class Test:
    begin: int
    cut: int          # after actual unquoted ->, before any subsequent whitespace
    end: int          # after actual physical line ending, if any
    op: bytes
    operands: tuple
    result: bytes
    flags: tuple
    context: tuple

def scan(line):
    """line excludes CRLF. Return tokens or ValueError; comments only unquoted token-start."""
    if any(c < 32 or c >= 128 for c in line):
        raise ValueError("outside documented line alphabet")
    out=[]; i=0; n=len(line)
    while i<n:
        if line[i]==32: i+=1; continue
        if line.startswith(b'--',i): break
        start=i; quote=line[i] in (39,34)
        if quote:
            q=line[i]; i+=1; value=bytearray()
            while True:
                if i>=n: raise ValueError("unclosed quote")
                c=line[i]; i+=1
                if c!=q: value.append(c); continue
                if i<n and line[i]==q: value.append(q); i+=1; continue
                break
            if i<n and line[i]!=32:
                raise ValueError("quoted token not separated")
            value=bytes(value)
        else:
            while i<n and line[i]!=32: i+=1
            value=line[start:i]
        out.append(Token(start,i,value,quote))
    return out

REQUIRED=(b'precision',b'rounding',b'maxexponent',b'minexponent')
DEFAULT={b'extended':b'1',b'clamp':b'0'}
CONTEXT=REQUIRED+tuple(DEFAULT)
def records(raw):
    """Yield metadata only for external scoring after frozen inference.
    Missing required directives are retained as None, not dropped.
    No file includes resolved (outer groups excluded prospectively).
    """
    state=DEFAULT.copy(); begin=0
    for wire in raw.splitlines(keepends=True):
        if wire.endswith(b'\r\n'): line=wire[:-2]
        elif wire.endswith(b'\n') or wire.endswith(b'\r'): line=wire[:-1]
        else: line=wire
        end=begin+len(wire)
        try: T=scan(line)
        except ValueError as e:
            yield ("malformed",begin,end,str(e)); begin=end; continue
        if not T:
            yield ("comment_or_blank",begin,end,None)
        elif not T[0].quoted and T[0].value.endswith(b':'):
            key=T[0].value[:-1].lower()
            if len(T)!=2:
                yield ("malformed_directive",begin,end,key)
            else:
                val=T[1].value
                state[key]=val.lower() if key==b'rounding' else val
                yield ("directive",begin,end,key)
        else:
            arrows=[i for i,t in enumerate(T) if t.value==b'->' and not t.quoted]
            if len(arrows)!=1 or not (3<=arrows[0]<=5) or len(T)<=arrows[0]+1 or T[0].quoted or T[1].quoted:
                yield ("malformed_test",begin,end,None)
            else:
                a=arrows[0]; t=Test(begin,begin+T[a].end,end,T[1].value.lower(),
                    tuple(x.value for x in T[2:a]),T[a+1].value,
                    tuple(sorted(x.value.lower() for x in T[a+2:])),
                    tuple((k,state.get(k)) for k in CONTEXT))
                yield ("test",begin,end,t)
        begin=end
    assert begin==len(raw)

def novelty_keys(t):
    """No result/flags in either key. Preserve operand lexical identity/context.
    'operation+tuple' is deliberately weaker than context-qualified duplication.
    """
    return (t.op,t.operands),(t.op,t.operands,t.context)

def generated_suffix(raw):
    """Candidate bytes generated after ->, from a FROZEN cap/stop policy.
    Return strict terminated (unquoted result token, condition multiset) or None.
    This parser is evaluator-only. Never used to select decoder output.
    """
    if not raw.endswith(b'\n'):return None
    line=raw[:-2] if raw.endswith(b'\r\n') else raw[:-1]
    if not line.startswith(b' '):return None
    try:T=scan(line)
    except ValueError:return None
    if not T:return None
    return T[0].value,tuple(sorted(x.value.lower()for x in T[1:]))

def match(t,reference_raw,pred):
    """Independent external metrics; exact line bytes and result/flags separately.
    Incomplete emission is a failure for all complete metrics.
    """
    q=generated_suffix(pred)
    return {
        'exact_raw':pred==reference_raw[t.cut:t.end] and q is not None,
        'complete_parsed':q is not None,
        'result_token_exact':q is not None and q[0]==t.result,
        'condition_multiset_exact':q is not None and q[1]==t.flags,
        'result_and_conditions':q is not None and q==(t.result,t.flags),
    }

if __name__=='__main__':
    # Manufactured syntax fixtures only. Deliberately no known operation law.
    s=(b'-- example\r\nprecision: 17\r\nrounding: Half_even\r\n'
       b'minExponent: -999\r\nmaxExponent: 999\r\n'
       b'id1 foo "a -> b" \'--\' -> "c "" d" LoST_DiGiTs -- z\r\n'
       b'id2 foo x "y" -> z\r\n')
    ts=[v for kind,_,__,v in records(s) if kind=='test']
    assert len(ts)==2
    assert ts[0].operands==(b'a -> b',b'--') and ts[0].result==b'c " d'
    assert dict(ts[0].context)[b'rounding']==b'half_even'
    assert all(match(t,s,s[t.cut:t.end])['result_and_conditions'] for t in ts)
    assert match(ts[0],s,b' "c "" d" lost_digits\n')['result_and_conditions']
    assert not match(ts[0],s,b' "c "" d" lost_digits')['result_and_conditions']
    assert not match(ts[0],s,b'"c "" d" lost_digits\n')['result_and_conditions']
    assert [x.value for x in scan(b"'--' -->")]==[b'--']
    print("manufactured format controls passed")
