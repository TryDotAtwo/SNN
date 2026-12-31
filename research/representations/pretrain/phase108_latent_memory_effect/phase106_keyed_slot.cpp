// Law-neutral typed slot (launch key, immutable word). Reader is eligible
// only when query key matches stored key under selected structural projection.
// Exact all-use source derivative with active key buckets.
#include "phase105_slot_memory.cpp"
#include <map>
namespace keyed_slot {
using slot_memory::Ledger;using slot_memory::Entry;using slot_memory::Delivery;using slot_memory::Stats;
using dynamic_provider::missing;using neutral_lift::divide;using dynamic_provider::maxR;
struct KEntry{Entry word;UI full,row;};
struct KStats{R expected[2],compatible[2],launches,zmax;U docs,events,stores,max_states,max_bucket[2],queries[2],hypothetical,named;double seconds;};
extern "C" int keyed_slot_exposure(void*model,const void*raw0,U n,const U*off,U docs,U program,U num,U den,U mem,double seconds,R*out_lengths,U D0,KStats*out)noexcept{
 try{if(!model||!out||!out_lengths||!off||!docs||off[0]||off[docs]!=n||!num||!den)throw std::invalid_argument("keyed slot packet");
  for(U d=0;d<docs;d++)if(off[d]>off[d+1]||off[d+1]>n)throw std::invalid_argument("keyed offsets");
  auto&m=*static_cast<frozen_context::Model*>(model);auto raw=static_cast<const uint8_t*>(raw0);Ledger X(m,raw,n,program,num,den,mem,seconds);if(D0!=m.st.maxdepth+1)throw std::invalid_argument("keyed D");
  KStats st{};st.zmax=one();std::fill(out_lengths,out_lengths+2*D0,R{});
  std::vector<std::vector<UI>>full(m.N.size()),row(m.F.size());std::vector<UI>used_full,used_row,wa;
  std::vector<KEntry>entries;std::vector<R>weights,G;std::vector<UI>head;std::vector<Delivery>delivery;
  W fixed=W(full.capacity()+row.capacity())*sizeof(std::vector<UI>);if(fixed+X.D.r.s.named>mem)throw std::length_error("keyed fixed payload");
  for(U doc=0;doc<docs;doc++){
   X.D.r.check();U a=off[doc],b=off[doc+1],L=b-a;X.prepare(a,b,true,false); // word_at and old f/G
   for(UI k:used_full)full[k].clear();for(UI k:used_row)row[k].clear();used_full.clear();used_row.clear();
   entries.clear();entries.push_back({{0,0,0},0,0});wa.assign(L,missing);std::map<std::pair<UI,UI>,UI>ids;
   for(U i=0;i<L;i++){UI v=X.word_at[i];if(v==missing)continue;UI s=X.D.states[i],r=m.N[s].emit;auto k=std::make_pair(s,v);auto it=ids.find(k);
    if(it==ids.end()){UI j=entries.size();ids.emplace(k,j);entries.push_back({X.words[v],s,r});wa[i]=j;}else wa[i]=it->second;++st.stores;
   }
   st.max_states=std::max<U>(st.max_states,entries.size()-1);weights.assign(entries.size(),R{});weights[0]=one();G=X.gauge;head.assign(L+1,missing);delivery.clear();delivery.reserve(L);
   W named=W(X.st.named)+fixed+W(entries.capacity())*sizeof(KEntry)+W(wa.capacity()+head.capacity()+used_full.capacity()+used_row.capacity())*sizeof(UI)+W(weights.capacity()+G.capacity())*sizeof(R)+W(delivery.capacity())*sizeof(Delivery)+W(ids.size())*(sizeof(std::pair<std::pair<UI,UI>,UI>)+4*sizeof(void*));
   if(named>mem)throw std::length_error("keyed doc cap");st.named=std::max(st.named,U(named));R total=one();
   for(U i=0;i<L;i++){
    if((i&1023)==0)X.D.r.check();
    for(UI h=head[i];h!=missing;h=delivery[h].next){auto &v=delivery[h];auto &k=entries[v.word];
     if(!weights[v.word].lo.m){if(full[k.full].empty())used_full.push_back(k.full);if(row[k.row].empty())used_row.push_back(k.row);full[k.full].push_back(v.word);row[k.row].push_back(v.word);}
     weights[v.word]=kp(weights[v.word],v.mass);total=kp(total,v.mass);
    }
    UI s=X.D.states[i],r=m.N[s].emit;R alpha=kt(G[i],total),Z=kp(ki(den),km(X.D.ev[i].expected,num)),f0=X.D.f[0],coeff=divide(km(G[i],den),kt(Z,f0));
    st.zmax=maxR(st.zmax,divide(Z,ki(den)));st.launches=kp(st.launches,divide(kt(alpha,X.D.f[i]),f0));
    for(unsigned mode=0;mode<2;mode++){
     auto &bucket=mode?row[r]:full[s];st.max_bucket[mode]=std::max<U>(st.max_bucket[mode],bucket.size());R ev{};
     for(UI v:bucket){auto&w=entries[v].word;++st.queries[mode];R q=X.D.probability(s,w.source,w.len);++st.hypothetical;ev=kp(ev,kt(weights[v],q));U l=std::min<U>(w.len,L-i);
      if(std::memcmp(raw+w.source,raw+a+i,l))continue;
      R c=l==w.len?one():X.D.probability(X.D.states[L],w.source+l,w.len-l),future=l==w.len?X.D.f[i+l]:one();
      R z=kt(coeff,kt(weights[v],kt(c,future)));out_lengths[mode*D0+l]=kp(out_lengths[mode*D0+l],z);st.compatible[mode]=kp(st.compatible[mode],z);
     }
     st.expected[mode]=kp(st.expected[mode],kt(kt(coeff,X.D.f[i]),ev));
    }
    UI v=wa[i];if(v!=missing){U end=i+X.D.ev[i].length;R x=divide(kt(alpha,km(X.D.ev[i].compatible,num)),Z),inc=divide(x,G[end]);UI k=delivery.size();delivery.push_back({v,inc,head[end]});head[end]=k;}
   }
   W buckets=0;for(auto&v:full)buckets+=W(v.capacity())*sizeof(UI);for(auto&v:row)buckets+=W(v.capacity())*sizeof(UI);
   if(named+buckets>mem)throw std::length_error("keyed bucket cap");st.named=std::max(st.named,U(named+buckets));++st.docs;st.events+=L;
  }
  st.seconds=elapsed(X.D.r.start);*out=st;return 0;
 }catch(const std::exception&e){fprintf(stderr,"keyed slot exposure: %s\n",e.what());return 2;}catch(...){return 3;}
}
}
