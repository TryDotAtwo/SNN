#pragma once
// Recent chronological occurrence snapshots for the existing Shared
// PPM/COPY topology. No raw/source fixture in this header.
#define PPM_CIC_NO_MAIN
#include "ppm_cic_online.cpp"
#undef PPM_CIC_NO_MAIN
struct OccRec {U sum=0;UI end=0;};
struct OccEvent {UI node=0,end=0;};
struct OccSlot {
 UI node=0,one=0;U head=0,free=0;std::vector<OccRec> V;
 U size()const{return node?(V.empty()?1:V.size()-head):0;}
 std::pair<U,U> upto(U t)const{
  if(!node)return {};
  if(V.empty())return one<=t?std::make_pair(U(1),U(one)):std::make_pair(U(0),U(0));
  auto it=std::upper_bound(V.begin()+head,V.end(),t,[](U a,const OccRec&b){return a<b.end;});
  U j=it-V.begin(),base=head?V[head-1].sum:0;
  return {j-head,j?V[j-1].sum-base:0};
 }
};
struct OccStats{
 U route=0,live_events=0,peak_events=0,slot_count=0,peak_slots=0,live_slots=0,occ_named=0,peak_occ_named=0,
   insertions=0,expirations=0,compactions=0,query_count=0,retire_cut=0,failed=0;
};
struct OccurrenceShared:Shared{
 bool occurrence=false,failed=false;U memory=0,event_cap=0,entry_cap=0,free_slot=0,live_slots=0;
 U first=0,events=0,multi_bytes=0,retired=0;
 std::vector<OccEvent>fifo;std::vector<OccSlot>slots;
 OccStats os{};
 static W legacy_records(U q){return W(q)*(W(q)*(q+1)/2+2*W(q));}
 static W occurrence_reserve(U q){
  // At most q^2 retained suffix occurrences. FIFO+slots+multi vectors
  // with head compaction, conservative stable capacity and temporary
  // growth allowance. Actual capacities separately measured.
  W E=W(q)*q;
  return E*(2*sizeof(OccEvent)+2*sizeof(OccSlot)+6*sizeof(OccRec));
 }
 static bool prefer(const Param&B,U H,int route){
  if(route<0||route>2)throw std::invalid_argument("snapshot route");
  if(route==1)return false;if(route==2)return true;
  U q=std::min(H,B.K);W old=legacy_records(q)*sizeof(Delta),neu=occurrence_reserve(q);
  // Named worst-horizon reserve and update-record proxy only.
  return neu<old && W(q)*(q+1)/2+q>2*W(q);
 }
 static U nodecap(const Param&B,U H,U mem,int route){
  U q=std::min(H,B.K),L=std::max<U>(B.D+1,B.K);
  W reserve=prefer(B,H,route)?occurrence_reserve(q):legacy_records(q)*sizeof(Delta);
  reserve+=2*W(H)+W(q+1)*2*sizeof(R)+2*W(std::min(L,H))*sizeof(UI);
  // Shared automatic PPM if D+1<=K. Otherwise original separate arena
  // capacity is charged as a conservative additional named reserve.
  if(B.D+1>B.K){
   W records=W(2)+W(H)*(3*W(std::min(B.D,H))+1);
   reserve+=std::min<W>(B.arena,W(2)*records*sizeof(PRec));
  }
  if(reserve>=mem)return 0;
  return std::min<U>(std::min<U>(UINT32_MAX,U((W(mem)-reserve)/sizeof(SharedNode))),checked(W(1)+intervals(H,L)));
 }
 static U parent_ring(const Param&B,U H,U cap,int route){
  return cap&&!prefer(B,H,route)?checked(legacy_records(std::min(H,B.K))):0;
 }
 OccurrenceShared(const Param&B,U horizon,U cap,bool keep,int mode,U replay,U mem,int route=0):
 Shared(B,horizon,prefer(B,horizon,route)?0:cap,parent_ring(B,horizon,cap,route),
        prefer(B,horizon,route)?true:keep,mode,replay),
 occurrence(prefer(B,horizon,route)),memory(mem){
  if(occurrence){
   max_nodes=cap;retain=keep;indexed=cap>0;share=indexed&&(mode==1||(mode==0&&B.D+1<=B.K));L=share?std::max<U>(B.D+1,B.K):B.K;
   U q=std::min(H,K);event_cap=checked(W(q)*q);entry_cap=std::min<U>(event_cap,UINT32_MAX-1);
   if(indexed&&occurrence_reserve(q)>memory)throw std::length_error("occurrence reserve");
   if(!retain&&(!indexed||W(cap)<W(1)+intervals(H,L)))throw std::invalid_argument("spectrum-only full horizon");
   if(indexed){N.push_back(SharedNode{});N[0].flags=CTX;}
   if(share)separate.reset();
   if(route==2&&!indexed)throw std::length_error("forced occurrence index cap");
   peak_payload=peak_nodes=peak_recent=0;
  }
  os.route=occurrence?2:1;stat2();
 }
 U occ_payload()const{return checked(W(fifo.capacity())*sizeof(OccEvent)+W(slots.capacity())*sizeof(OccSlot)+multi_bytes);}
 U payload()const{return checked(W(Shared::payload())+(occurrence?occ_payload():0));}
 void stat2(){
  peak_payload=std::max(peak_payload,payload());peak_nodes=std::max<U>(peak_nodes,N.size());peak_recent=std::max(peak_recent,recent_records);
  os.live_events=events;os.peak_events=std::max(os.peak_events,events);os.slot_count=slots.size();os.peak_slots=std::max(os.peak_slots,U(slots.size()));
  os.live_slots=live_slots;os.occ_named=occ_payload();os.peak_occ_named=std::max(os.peak_occ_named,os.occ_named);
  os.retire_cut=retired;os.failed=failed;
 }
 void clear_index(){
  std::vector<OccEvent>().swap(fifo);std::vector<OccSlot>().swap(slots);
  first=events=multi_bytes=free_slot=live_slots=recent_records=0;
 }
 void prepare(){
  if(failed)throw std::runtime_error("failed online occurrence session");
  if(!occurrence){Shared::prepare();return;}
  if(t>=H)throw std::length_error("external frame horizon");
  U n=std::min(L,t+1);
  if(indexed&&W(N.size())+n>max_nodes){
   if(!retain||share&&t>max_replay)throw std::length_error("exact occurrence fallback replay cap");
   // The PPM replay uses only retained raw/logical flags, not donor slots.
   // Release recent index before temporary separate arena construction.
   clear_index();Shared::abandon();stat2();
  }
 }
 void change_bytes(U before,U after){
  W p=W(before)*sizeof(OccRec),q=W(after)*sizeof(OccRec);
  if(p>multi_bytes)throw std::runtime_error("occurrence capacity ledger");
  multi_bytes=checked(W(multi_bytes)-p+q);
 }
 void reserve_multi(OccSlot&s,U n){
  if(n>s.V.capacity()){
   U before=s.V.capacity();peak_scratch=std::max(peak_scratch,checked(W(before)*sizeof(OccRec)));
   s.V.reserve(size_t(n));change_bytes(before,s.V.capacity());
  }
 }
 void drop_multi(OccSlot&s){
  U before=s.V.capacity();std::vector<OccRec>().swap(s.V);change_bytes(before,0);s.head=0;
 }
 U allocate(UI v,UI e){
  if(N[v].total)throw std::runtime_error("duplicate occurrence slot");
  U id=0;
  if(free_slot){
   id=free_slot;auto&s=slots[id-1];free_slot=s.free;if(s.node||!s.V.empty()||s.V.capacity())throw std::runtime_error("free occurrence slot");s.free=0;s.node=v;s.one=e;s.head=0;
  }else{
   if(slots.size()>=entry_cap)throw std::length_error("occurrence slots");
   if(slots.capacity()==slots.size()){
    U before=slots.capacity(),need=slots.size()+1,next=std::min<U>(entry_cap,std::max<U>(need,before?2*before:1));
    peak_scratch=std::max(peak_scratch,checked(W(before)*sizeof(OccSlot)));slots.reserve(size_t(next));
   }
   slots.emplace_back();id=slots.size();slots.back().node=v;slots.back().one=e;
  }
  N[v].total=id;live_slots++;return id;
 }
 void fifo_push(UI v,UI e){
  if(events>=event_cap)throw std::length_error("occurrence queue");
  if(events==fifo.size()){
   U before=fifo.size(),n=std::min<U>(event_cap,std::max<U>(events+1,before?2*before:1));
   std::vector<OccEvent>z(size_t(n),OccEvent{});peak_scratch=std::max(peak_scratch,checked(W(before)*sizeof(OccEvent)));
   for(U j=0;j<events;j++)z[j]=fifo[(first+j)%before];fifo.swap(z);first=0;
  }
  fifo[(first+events)%fifo.size()]={v,e};events++;
 }
 void insert(UI v,UI e){
  U id=N[v].total;
  if(!id)allocate(v,e);
  else{
   if(id>slots.size())throw std::runtime_error("occurrence slot index");auto&s=slots[id-1];if(s.node!=v)throw std::runtime_error("occurrence node");
   if(s.V.empty()){
    if(s.one>=e)throw std::runtime_error("occurrence chronology");
    reserve_multi(s,2);s.V.push_back({s.one,s.one});s.V.push_back({checked(W(s.one)+e),e});s.one=0;
   }else{
    if(s.V.back().end>=e)throw std::runtime_error("occurrence chronology");
    if(s.V.size()==s.V.capacity()){
     U next=checked(std::min<W>(W(2)*event_cap,std::max<W>(W(s.V.size())+1,W(2)*s.V.capacity())));
     if(next<=s.V.size())throw std::length_error("occurrence vector");
     reserve_multi(s,next);
    }
    s.V.push_back({checked(W(s.V.back().sum)+e),e});
   }
  }
  fifo_push(v,e);os.insertions++;
 }
 void remove(UI v,UI e){
  U id=N[v].total;if(!id||id>slots.size())throw std::runtime_error("missing occurrence");auto&s=slots[id-1];
  if(s.node!=v)throw std::runtime_error("occurrence removal node");
  if(s.V.empty()){
   if(s.one!=e)throw std::runtime_error("occurrence removal order");
   N[v].total=0;s.node=s.one=0;s.head=0;s.free=free_slot;free_slot=id;if(!live_slots)throw std::runtime_error("occurrence live slots");live_slots--;
  }else{
   if(s.head>=s.V.size()||s.V[s.head].end!=e)throw std::runtime_error("occurrence removal order");
   s.head++;U keep=s.V.size()-s.head;
   if(keep==1){s.one=s.V[s.head].end;drop_multi(s);}
   else if(s.head>=keep){
    std::vector<OccRec>z;z.reserve(size_t(keep));U base=s.V[s.head-1].sum;
    for(U j=s.head;j<s.V.size();j++)z.push_back({s.V[j].sum-base,s.V[j].end});
    U before=s.V.capacity();peak_scratch=std::max(peak_scratch,checked(W(z.capacity())*sizeof(OccRec)));
    s.V.swap(z);s.head=0;change_bytes(before,s.V.capacity());os.compactions++;
   }
  }
  os.expirations++;
 }
 void expire(U t0){
  U cut=t0>=K?t0-K+1:0;
  while(events&&fifo[first].end<=cut){auto e=fifo[first];first=(first+1)%fifo.size();events--;remove(e.node,e.end);}
  retired=cut;
 }
 CF snapshot(UI v,U m,U d){
  os.query_count++;
  if(!v||v>=N.size()||!d||d>K||m>t)throw std::runtime_error("occurrence snapshot ABI");
  U k=K-d+1,far=m>=K-d?m-(K-d):0;
  if(far<retired)throw std::runtime_error("snapshot before retained aggregate");
  U id=N[v].total,old=N[v].count,n=0,a=0,sn=0,sa=0;
  if(id){
   if(id>slots.size()||slots[id-1].node!=v)throw std::runtime_error("snapshot slot");auto&s=slots[id-1];U size=s.size();if(size>old)throw std::runtime_error("snapshot count");old-=size;
   std::tie(n,sn)=s.upto(m);std::tie(a,sa)=s.upto(far);
  }
  if(a>n||sa>sn)throw std::runtime_error("snapshot prefix sum");
  W total=W(old+a)*k+W(n-a)*(m+1);if(total<sn-sa)throw std::runtime_error("snapshot mass");total-=sn-sa;
  CF z{checked(W(old)+n),checked(total)};
  if(z.count>z.total||z.total>intervals(m,K))throw std::runtime_error("snapshot donor count");return z;
 }
 void append(unsigned c){
  if(failed)throw std::runtime_error("failed occurrence session");
  try{
   if(!occurrence){Shared::append(c);stat2();return;}
   prepare();U n=std::min(L,t+1),q=std::min(K,t+1),nt=t+1;
   if(indexed){
    size_t need=N.size()+n;if(N.capacity()<need){peak_scratch=std::max<U>(peak_scratch,checked(W(N.capacity())*sizeof(SharedNode)));N.reserve(std::min<U>(max_nodes,std::max<U>(need,2*U(N.capacity()))));}
    std::vector<UI>S;S.reserve(n);S.push_back(child(0,c));for(U j=1;j<n;j++)S.push_back(child(suffix[j-1],c));
    if(share){
     mark_out(S[0]);for(U j=1;j<=B.D&&j<=t;j++){
      UI u=suffix[j-1];if(!(N[u].flags&CTX)){
       if(logical_used+2>B.arena/sizeof(PRec)){logical_drop++;break;}
       N[u].flags|=CTX;logical_used+=2;
      }mark_out(S[j]);
     }
    }
    expire(nt);
    for(U j=0;j<n;j++){
     UI v=S[j];if(N[v].count==UINT32_MAX)throw std::overflow_error("true substring count");N[v].count++;
     if(j<q&&nt>retired)insert(v,UI(nt));
    }
    suffix.swap(S);updates=checked(W(updates)+n);recent_records=events;N[0].total=intervals(nt,K);
   }
   if(!share){size_t pos=hist.size();hist.push_back(char(c));separate->observe(hist,pos);if(hist.size()>B.D)hist.erase(0,hist.size()-B.D);}
   if(retain)raw.push_back(char(c));t++;stat2();
  }catch(...){failed=true;os.failed=1;throw;}
 }
 CF extension(U l,unsigned c){
  if(!occurrence)return Shared::extension(l,c);
  if(failed)throw std::runtime_error("failed occurrence session");
  if(l>=K||l>t)return {};
  if(!indexed){scan_queries++;scan_bytes=checked(W(scan_bytes)+t-l);return direct_count(raw,t,l,c,K);}
  index_queries++;UI v=find(l?suffix[l-1]:0,c);return v?snapshot(v,t-l,l+1):CF{};
 }
 std::array<CF,256> all(U l){
  if(!occurrence)return Shared::all(l);
  if(failed)throw std::runtime_error("failed occurrence session");
  if(l>=K||l>t)return {};
  if(!indexed){scan_queries++;scan_bytes=checked(W(scan_bytes)+t-l);return direct_all(raw,t,l,K);}
  index_queries++;std::array<CF,256>Z{};UI u=l?suffix[l-1]:0;
  for(UI v=N[u].first;v;v=N[v].next)Z[N[v].byte]=snapshot(v,t-l,l+1);
  return Z;
 }
 std::string sample_word(std::mt19937_64&r){
  if(!occurrence)return Shared::sample_word(r);
  if(!indexed||!t||failed)throw std::runtime_error("occurrence spectrum sample");UI u=0;U d=0;std::string out;
  for(;;){
   CF z=d?snapshot(u,t,d):CF{0,intervals(t,K)};U v=below(r,z.total);if(v<z.count)return out;v-=z.count;
   if(d>=K)throw std::runtime_error("copy terminal");
   UI s=N[u].first;while(s){CF q=snapshot(s,t,d+1);if(v<q.total)break;v-=q.total;s=N[s].next;}
   if(!s)throw std::runtime_error("copy spelling sample");out.push_back(char(N[s].byte));u=s;d++;
  }
 }
};
