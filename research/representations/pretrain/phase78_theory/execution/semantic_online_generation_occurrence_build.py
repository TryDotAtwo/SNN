"""Build the occurrence/barrier variant from the actual root SemGen source.
Fail if source ABI changed; no replacement of parser, base, semantic law.
"""
from pathlib import Path
import sys

def patch(s):
 def one(a,b):
  nonlocal s
  if s.count(a)!=1:raise ValueError("source ABI changed: "+a[:120])
  s=s.replace(a,b)
 one('#define PPM_CIC_NO_MAIN\n#include "ppm_cic_online.cpp"\n#undef PPM_CIC_NO_MAIN','#include "ppm_cic_occurrence.hpp"')
 one('Shared S0;','OccurrenceShared S0;')
 a=s.index(' static U nodecap(');b=s.index('\n SemGen(',a)
 s=s[:a]+' static U nodecap(const Param&B,U H,U mem,int route){return OccurrenceShared::nodecap(B,H,mem,route);}'+s[b:]
 one('SemGen(std::string z,U a,U b,U h,U memory):','SemGen(std::string z,U a,U b,U h,U memory,int route=0):')
 one('S0(B,h,nodecap(B,h,memory),ring_bound(std::min(h,B.K)),true,0,h)','S0(B,h,nodecap(B,h,memory,route),true,0,h,memory,route)')
 one('void launch(const char*z,U n){if(ready||','void launch(const char*z,U n){if(S0.failed||ready||')
 one('R observe(unsigned c){if(c>=256||!ready)','R observe(unsigned c,bool copy_barrier=false,bool native_barrier=false){if(S0.failed||c>=256||!ready)')
 one('CF z=S0.extension(i,c);if(z.count)','CF z=S0.extension(i,c);if(copy_barrier)z.count=z.total;if(z.count)')
 one('if(w.at+1==w.w->size())a=plus(a,w.q);','if(native_barrier||w.at+1==w.w->size())a=plus(a,w.q);')
 # A failed mutable call cannot be reused; exact fallback belongs to host
 # replay of committed raw history, not a half-mutated streaming state.
 for name in ('launch','weights','greedy','observe'):
  start=s.index('extern "C" int semgen_'+name+'(')
  end=s.index('\n',start) if '\n' in s[start:] else len(s)
  line=s[start:end]
  old='catch(...){return 2;}'
  if line.count(old)!=1:raise ValueError("C ABI changed")
  s=s[:start]+line.replace(old,'catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}')+s[end:]
 one('auto&q=*static_cast<SemGen*>(p);out[0]=q.A;','auto&q=*static_cast<SemGen*>(p);if(q.S0.failed)return 2;out[0]=q.A;')
 s+='\n'+r'''
extern "C" void* semgen_occ_new(const void*z,U n,U a,U b,U H,U mem,int route,int*rc)noexcept{
 try{if(!rc)return nullptr;*rc=1;auto p=std::make_unique<SemGen>(std::string((const char*)z,n),a,b,H,mem,route);*rc=0;return p.release();}catch(...){if(rc)*rc=2;return nullptr;}
}
extern "C" int semgen_observe_barrier(void*p,unsigned c,int copy_hit,int native_hit,R*out)noexcept{
 try{if(!p||!out||copy_hit<0||copy_hit>1||native_hit<0||native_hit>1)return 1;*out=static_cast<SemGen*>(p)->observe(c,copy_hit,native_hit);return 0;}
 catch(...){if(p)static_cast<SemGen*>(p)->S0.failed=true;return 2;}
}
extern "C" int semgen_occ_stats(void*p,OccStats*out)noexcept{
 try{if(!p||!out)return 1;auto&s=static_cast<SemGen*>(p)->S0;s.stat2();*out=s.os;return 0;}catch(...){return 2;}
}
extern "C" int semgen_occ_counts(void*p,U age,unsigned c,U*out)noexcept{
 try{if(!p||!out||c>=256)return 1;auto&s=static_cast<SemGen*>(p)->S0;auto q=s.extension(age,c);out[0]=q.count;out[1]=q.total;return 0;}catch(...){return 2;}
}
'''
 return s

if __name__=='__main__':
 old=Path(sys.argv[1]if len(sys.argv)>1 else 'semantic_online_generation.cpp')
 out=Path(sys.argv[2]if len(sys.argv)>2 else 'semantic_online_generation_occurrence.cpp')
 if old.resolve()==out.resolve():raise ValueError("keep original source")
 out.write_text(patch(old.read_text()))
