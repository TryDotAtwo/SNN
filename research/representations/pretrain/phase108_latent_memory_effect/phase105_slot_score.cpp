// Actual learned latent store/read law. Exact finite, banded state chart.
#include "phase105_slot_memory.cpp"
namespace slot_memory {
struct ScoreStats{R relative,paid;U docs,events,states,max_states,read_terms,write_terms,strict_terms,cache_hits,cache_misses,named;double seconds;};
extern "C" int slot_read_score(void*model,const void*raw0,U n,const U*off,U docs,U program,U writer_num,U writer_den,U reader_num,U reader_den,I fee,U mem,double seconds,ScoreStats*out)noexcept{
 try{if(!model||!out||!off||!docs||off[0]||off[docs]!=n||!writer_den||!reader_den||!writer_num)throw std::invalid_argument("slot score packet");
  for(U j=0;j<docs;j++)if(off[j]>off[j+1]||off[j+1]>n)throw std::invalid_argument("slot score offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);
  Ledger X(m,raw,n,program,writer_num,writer_den,mem,seconds);W den=W(writer_den)*reader_den,wu=W(writer_num)*reader_den,ru=W(reader_num)*writer_den;
  R total=one();ScoreStats st{};std::vector<R>ring;
  for(U d=0;d<docs;d++){
   X.D.r.check();U a=off[d],b=off[d+1],L=b-a;X.prepare(a,b,false);U H=X.words.size(),K=std::min<U>(L,m.st.maxdepth)+1;
   if(W(K)*H>SIZE_MAX/sizeof(R)||W(X.st.named)+W(K)*H*sizeof(R)>mem)throw std::length_error("slot band cap");
   ring.assign(size_t(K*H),R{});W named=W(X.st.named)+W(ring.capacity())*sizeof(R);if(named>mem)throw std::length_error("slot actual band");
   st.named=std::max(st.named,U(named));std::fill_n(ring.begin()+U(L%K)*H,H,one());
   for(U i=L;i;){--i;if((i&1023)==0)X.D.r.check();U rem=L-i;auto &e=X.D.ev[i];R Z0=kp(ki(den),km(e.expected,wu)),write{};
    if(e.compatible.lo.m){write=km(e.compatible,wu);if(e.length<=rem){UI v=X.word_at[i];if(v==missing)throw std::logic_error("slot complete writer");write=kt(write,ring[U((i+e.length)%K)*H+v]);}else ++st.strict_terms;++st.write_terms;}
    UI q=X.D.states[i];for(UI v=0;v<H;v++){
     R Z=Z0,z=kp(km(ring[U((i+1)%K)*H+v],den),write);
     if(v&&reader_num){auto &w=X.words[v];R expected=X.hypothetical(q,v);Z=kp(Z,km(expected,ru));U l=std::min<U>(w.len,rem);
      if(std::memcmp(raw+w.source,raw+a+i,l)==0){R c=l==w.len?one():X.D.probability(X.D.states[L],w.source+l,w.len-l);R r=km(c,ru);
       if(l==w.len)r=kt(r,ring[U((i+l)%K)*H+v]);else ++st.strict_terms;z=kp(z,r);++st.read_terms;}
     }
     ring[U(i%K)*H+v]=divide(z,Z);
    }
   }
   total=kt(total,ring[0]);st.docs++;st.events+=L;st.states+=H;st.max_states=std::max(st.max_states,H);
  }
  st.relative=st.paid=total;for(auto*p:{&st.paid.lo,&st.paid.hi})if(p->m){__int128 e=__int128(p->e)-__int128(8)*fee;if(e<-KAT_EXP||e>KAT_EXP)throw std::length_error("slot fee");p->e=I(e);}
  st.cache_hits=X.st.cache_hits;st.cache_misses=X.st.cache_misses;st.seconds=elapsed(X.D.r.start);*out=st;return 0;
 }catch(const std::exception&e){fprintf(stderr,"slot score: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
