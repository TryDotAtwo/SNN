// Selected-context raw/continuation count collection and exact directed
// grouped affine-law scoring. No corpus I/O, no model selection here.
#include "frozen_context_native.cpp"
namespace mkn_native {
using namespace frozen_context;using US=uint16_t;
struct CountStats{
 U bytes=0,docs=0,fit_bytes=0,fit_docs=0,contexts=0,nodes=0,edges=0,matches=0,fit_matches=0,leaf_pairs_fit=0,leaf_pairs_cal=0,named=0,dense_bytes=0;
 double prepare=0,scan=0,total=0;
};
struct InLaw{U parent,wo,wn,lambda;};
static_assert(sizeof(InLaw)==32);
static CountStats collect(const uint8_t*ctx,U nc,const InRow*rows,U nr,const uint8_t*raw,U n,const U*docs,U nd,U fitd,
 UI*rawfit,UI*rawfull,US*contfit,US*contfull,UI*leaffit,UI*leafcal,U memory,double seconds,int go,bool onlyleaf){
 auto start=Clock::now();if(n>=UINT32_MAX||nr>=UINT32_MAX||!nd||fitd>nd||n&&!raw||!docs||docs[0]||docs[nd]!=n||!leaffit||!leafcal||nr&&!onlyleaf&&(!rawfit||!rawfull||!contfit||!contfull))throw std::invalid_argument("MKN count ABI");
 for(U j=0;j<nd;j++)if(docs[j]>docs[j+1])throw std::invalid_argument("MKN document offsets");
 W cells=W(nr)*256,lcells=W(nr+1)*256,packet=W(n)+nc+W(nr)*sizeof(InRow)+W(nd+1)*sizeof(U)+lcells*2*sizeof(UI);
 if(!onlyleaf)packet+=cells*(2*sizeof(UI)+2*sizeof(US)+5*sizeof(U));
 if(packet>=memory||packet>SIZE_MAX)throw std::length_error("MKN count packet cap");
 Model m(ctx,nc,rows,nr,nullptr,0,U(W(memory)-packet),0,0,seconds);
 if(m.st.peak_named+packet>memory)throw std::length_error("MKN context prepare cap");
 CountStats s;s.bytes=n;s.docs=nd;s.fit_docs=fitd;s.fit_bytes=docs[fitd];s.contexts=nr;s.nodes=m.N.size();s.edges=m.E.size();
 m.dense_goto(go,n,0,seconds,start);s.dense_bytes=m.st.dense_bytes;
 std::vector<U>seen;if(!onlyleaf)seen.resize(size_t(cells)*5,0);
 W named=packet+m.named();if(named>memory)throw std::length_error("MKN actual count cap");s.named=checked(named);
 std::fill_n(leaffit,size_t(lcells),UI(0));std::fill_n(leafcal,size_t(lcells),UI(0));
 if(!onlyleaf&&nr){std::fill_n(rawfull,size_t(cells),UI(0));std::fill_n(rawfit,size_t(cells),UI(0));std::fill_n(contfit,size_t(cells),US(0));std::fill_n(contfull,size_t(cells),US(0));}
 auto continuation=[&](US*out){for(U k=0;k<U(cells);k++){U z=0;for(unsigned j=0;j<5;j++)z+=__builtin_popcountll(seen[5*k+j]);if(z>257)throw std::logic_error("MKN distinct predecessors");out[k]=US(z);}};
 auto copyfit=[&](){if(!onlyleaf&&nr){std::copy_n(rawfull,size_t(cells),rawfit);continuation(contfit);}s.fit_matches=s.matches;};
 s.prepare=elapsed(start);auto stime=Clock::now();SessionStats tmp;
 for(U d=0;d<nd;d++){
  if(d==fitd)copyfit();
  UI state=0;UI*out=d<fitd?leaffit:leafcal;U a=docs[d],b=docs[d+1];
  for(U i=a;i<b;i++){
   if((i&65535)==0)timecheck(start,seconds);unsigned y=raw[i];UI leaf=m.N[state].emit;if(leaf>nr)throw std::logic_error("MKN selected context");
   ++out[U(leaf)*256+y];
   if(!onlyleaf)for(UI j=leaf;j;j=m.F[j].parent){
    U q=U(j-1)*256+y,depth=rows[j-1].cl;
    if(depth>i-a)throw std::logic_error("MKN context chronology");
    unsigned prev=depth==i-a?256:raw[i-depth-1];
    ++rawfull[q];seen[5*q+(prev>>6)]|=U(1)<<(prev&63);++s.matches;
   }
   state=m.step(state,y,tmp);
  }
 }
 if(fitd==nd)copyfit();if(!onlyleaf&&nr)continuation(contfull);
 for(U k=0;k<U(lcells);k++){s.leaf_pairs_fit+=leaffit[k]!=0;s.leaf_pairs_cal+=leafcal[k]!=0;}
 s.scan=elapsed(stime);timecheck(start,seconds);s.total=elapsed(start);return s;
}
static Score grouped(const InLaw*law,U nl,const InWeight*w,U nw,const UI*leaf,U nr,const UI*hist,U cpbytes,unsigned ticks,U memory,double seconds){
 auto start=Clock::now();if(nl>=UINT32_MAX||nr>=UINT32_MAX||nl&&!law||nw&&!w||!leaf||!hist||!ticks||ticks>55)throw std::invalid_argument("MKN score ABI");
 W packet=W(nl)*sizeof(InLaw)+W(nw)*sizeof(InWeight)+W(nr+1)*sizeof(UI)*257;
 W graph=W(nl+1)*(sizeof(Row)+sizeof(UI)*2)+W(nw)*sizeof(Weight);
 if(packet+graph>=memory||packet+graph>SIZE_MAX)throw std::length_error("MKN score cap");
 Model m(nullptr,0,nullptr,0,nullptr,0,U(W(memory)-packet),0,0,seconds);
 m.F.resize(nl+1);m.A.reserve(nw);m.F[0].D=256;m.F[0].map=0;
 std::vector<UI>depth(nl+1,0);U cursor=0,chain=0;
 for(U j=0;j<nl;j++){
  timecheck(start,seconds);auto x=law[j];if(x.parent>j||x.wo!=cursor||x.wn>nw-cursor||x.wn>256||!x.lambda)throw std::invalid_argument("MKN affine DAG");
  Row r;r.parent=UI(x.parent);r.off=cursor;r.n=x.wn;r.lambda=x.lambda;r.den=x.lambda;U prev=UINT64_MAX;
  for(U k=0;k<x.wn;k++){
   auto q=w[cursor+k];if(q.byte>=256||!q.ticket||prev!=UINT64_MAX&&q.byte<=prev)throw std::invalid_argument("MKN local ticket");
   prev=q.byte;r.den+=q.ticket;m.A.push_back({q.ticket,uint8_t(q.byte)});
  }
  cursor+=x.wn;auto&p=m.F[r.parent];r.bits=checked(W(p.bits)+wb(r.den));if(p.D&&r.den<=~W(0)/p.D)r.D=p.D*r.den;
  depth[j+1]=depth[r.parent]+1;chain=std::max<U>(chain,depth[j+1]);m.F[j+1]=r;
 }if(cursor!=nw)throw std::invalid_argument("MKN affine trailing weights");
 m.chain.reserve(chain);m.st.maxchain=chain;W named=packet+m.named()+W(depth.capacity())*sizeof(UI);
 if(named>memory)throw std::length_error("MKN score actual cap");
 Score s;s.ticks=ticks;s.route=1;s.named_scratch=checked(named);s.prepare=elapsed(start);auto qt=Clock::now();Log l(ticks,m.logcache,s);W lo=0,hi=0;
 for(U j=0;j<=nr;j++){
  if(leaf[j]>nl)throw std::invalid_argument("MKN selected leaf map");
  timecheck(start,seconds);
  for(unsigned y=0;y<256;y++){U n=hist[j*256+y];if(!n)continue;auto q=m.loss(leaf[j],y,l,s,nullptr);lo=add(lo,mul(q.first,n));hi=add(hi,mul(q.second,n));s.events=checked(W(s.events)+n);++s.pairs;}
 }
 W fee=mul(W(cpbytes)*8,W(1)<<ticks);s.raw_lo=word(lo);s.raw_hi=word(hi);s.paid_lo=word(add(lo,fee));s.paid_hi=word(add(hi,fee));s.score=elapsed(qt);timecheck(start,seconds);s.total=elapsed(start);return s;
}
extern "C" int mkn_collect(const void*ctx,U nc,const InRow*rows,U nr,const void*raw,U n,const U*docs,U nd,U fitd,UI*rawfit,UI*rawfull,US*contfit,US*contfull,UI*leaffit,UI*leafcal,U memory,double seconds,int go,int onlyleaf,CountStats*out)noexcept{
 try{if(!out)return 2;*out=collect(static_cast<const uint8_t*>(ctx),nc,rows,nr,static_cast<const uint8_t*>(raw),n,docs,nd,fitd,rawfit,rawfull,contfit,contfull,leaffit,leafcal,memory,seconds,go,onlyleaf!=0);return 0;}catch(...){return 2;}
}
extern "C" int mkn_score(const InLaw*law,U nl,const InWeight*w,U nw,const UI*leaf,U nr,const UI*hist,U cpbytes,unsigned ticks,U memory,double seconds,Score*out)noexcept{
 try{if(!out)return 2;*out=grouped(law,nl,w,nw,leaf,nr,hist,cpbytes,ticks,memory,seconds);return 0;}catch(...){return 2;}
}
} // namespace mkn_native

