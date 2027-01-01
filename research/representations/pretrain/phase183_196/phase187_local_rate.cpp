// Directed actual target ratio product for arbitrary proper per-symbol gate.
#define main cic_reference_main
#include "causal_interval_copy.cpp"
#undef main
static bool lessS(S a,S b){if(!a.m)return b.m!=0;if(!b.m)return false;return a.e!=b.e?a.e<b.e:a.m<b.m;}
static R mix(R x,U a,U b){if(!b||a>b)throw std::domain_error("proper gate");return plus(rat(one(),b-a,b),rat(x,a,b));}
static void report(R v){std::cout<<"{\"lo_m\":"<<v.lo.m<<",\"lo_e\":"<<v.lo.e<<",\"hi_m\":"<<v.hi.m<<",\"hi_e\":"<<v.hi.e<<"}\n";}
int main(int argc,char**argv){try{
 if(argc!=5&&argc!=7)throw std::domain_error("ledger score a b or upper a b c d");std::string s=read(argv[1]);if(s.size()<12||s.compare(0,4,"RLI1"))throw std::domain_error("RLI1");U n=u64(s.data()+4);if(n>(std::numeric_limits<U>::max()-12)/32||s.size()!=12+32*n)throw std::domain_error("exact event extent");std::string kind=argv[2];U a=std::stoull(argv[3]),b=std::stoull(argv[4]);U c=argc==7?std::stoull(argv[5]):a,d=argc==7?std::stoull(argv[6]):b;if(!b||!d||a>b||c>d)throw std::domain_error("proper gate");R v=one();S h=one().hi;
 // Conservative exponent admission before signed arithmetic in the
 // reused interval primitives. Every event contributes at most its
 // endpoint exponent magnitudes plus bounded 64-bit normalization,
 // integer-ratio and addition shifts. Compare/align differences also fit.
 W eb=0;auto ab=[](I x)->W{return x<0?W(-__int128(x)):W(x);};
 for(U i=0;i<n;i++){auto p=s.data()+12+32*i; eb+=ab(I(u64(p+8)))+ab(I(u64(p+24)))+512; if(eb>W(std::numeric_limits<I>::max())/4)throw std::domain_error("actual interval exponent extent");}
 for(U i=0;i<n;i++){auto p=s.data()+12+32*i;R x{{u64(p),I(u64(p+8))},{u64(p+16),I(u64(p+24))}};if(x.lo.m<(U(1)<<63)||x.hi.m<(U(1)<<63)||lessS(x.hi,x.lo))throw std::domain_error("positive ratio interval");if(kind=="score"){v=times(v,mix(x,a,b));}else if(kind=="upper"){S p=mix(x,a,b).hi,q=mix(x,c,d).hi;h=mul(h,lessS(p,q)?q:p,true);}else throw std::domain_error("mode");}
 if(kind=="upper")v={h,h};report(v);return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
