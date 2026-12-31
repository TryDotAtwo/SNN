// Shared descriptor FP inside/outside proposal engine. Exact integer
// chart and final whole-code accept/reject remain prior audited ABI.
#include "native_grouped_dictionary.cpp"
struct IOPlan{U nodes,product_nodes,terms,rows,logical_bytes;double max_qsum_error,max_weight_error;};
struct IORun{U product_nodes,sum_nodes,zero_product_nodes,terms,outer_products,sparse_adjoint_rows,round_clamps;};
static_assert(sizeof(IOPlan)==56&&sizeof(IORun)==56,"IO ABI");
static double zr(const Z&a,const Z&b){
 if(a==0)return 0.;if(a<0||b<=0)throw std::domain_error("positive ratio");
 long ea=0,eb=0;double x=mpz_get_d_2exp(&ea,a.get_mpz_t()),y=mpz_get_d_2exp(&eb,b.get_mpz_t());
 long e=ea-eb;if(e>INT_MAX)throw std::overflow_error("ratio exponent");if(e<INT_MIN)return 0.;
 double z=std::ldexp(x/y,int(e));if(!std::isfinite(z)||z<0.)throw std::domain_error("ratio float");return z;
}
struct IOHandle{
 const BHandle &B;U J,C,R;int64_t next;std::vector<double>q,adj,w;
 std::vector<BGroup>rows;std::vector<long double>proj,ma,mb,ca,cb;
 IOPlan plan{};IORun done{};
 IOHandle(const BHandle&b,double*K,U Kcap,U memory):B(b),J(b.N.size()),C(b.C),R(0),next(int64_t(J)){
  if(!b.ready||J>INT64_MAX||!K||muln(muln(C,C),C)>Kcap)throw std::domain_error("ready chart/kernel");
  U n=muln(J,C);rows=b.grouped(b.oldmodel);R=rows.size();U physical=0;for(const auto &r:rows)physical=addn(physical,r.p.bytes);
  W bytes=sizeof(IOHandle)+W(2)*n*sizeof(double)+W(b.E.size())*sizeof(double)
   +W(R)*(sizeof(BGroup)+sizeof(long double))+physical+W(4)*C*sizeof(long double);
  if(bytes>memory||bytes>NIL||n>SIZE_MAX/sizeof(double))throw std::length_error("IO payload");
  plan.nodes=J;plan.terms=b.E.size();plan.rows=R;plan.logical_bytes=U(bytes);
  q.resize(n);adj.assign(n,0.);w.resize(b.E.size());proj.resize(R);
  ma.resize(C);mb.resize(C);ca.resize(C);cb.resize(C);
  for(U j=0;j<J;j++){
   auto&m=b.M[j];double*z=q.data()+j*C;long double s=0.;
   if(m.route==0){double d=double(bnum<U>(m.mass));for(U y=0;y<C;y++){z[y]=double(b.value<U>(j,y,false))/d;s+=z[y];}}
   else if(m.route==1){long double d=static_cast<long double>(bnum<W>(m.mass));for(U y=0;y<C;y++){z[y]=double(static_cast<long double>(b.value<W>(j,y,false))/d);s+=z[y];}}
   else for(U y=0;y<C;y++){z[y]=zr(b.value<Z>(j,y,false),m.mass);s+=z[y];}
   if(!(s>0.)||!std::isfinite(s))throw std::domain_error("inside norm");
   plan.max_qsum_error=std::max(plan.max_qsum_error,double(std::abs(s-1.L)));for(U y=0;y<C;y++)z[y]=double(z[y]/s);
   auto n=b.N[j];if(n.kind==0)continue;long double h=0.;
   if(n.kind==1)plan.product_nodes++;
   for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=b.E[i];Z m0=bz(t.m)*b.M[t.a].count;if(n.kind==1)m0*=b.M[t.b].count;
    w[i]=zr(m0,m.count);h+=w[i];
   }
   if(!(h>0.)||!std::isfinite(h))throw std::domain_error("weight norm");
   plan.max_weight_error=std::max(plan.max_weight_error,double(std::abs(h-1.L)));
   for(U i=n.begin;i<n.begin+n.count;i++)w[i]=double(w[i]/h);
  }
  for(auto o:b.O){double p=q[U(o.node)*C+o.y];if(!(p>0.))throw std::domain_error("zero observed proposal");double &a=adj[U(o.node)*C+o.y];a+=double(o.count)/p;if(!std::isfinite(a))throw std::overflow_error("proposal adjoint");}
  for(U a=0;a<C;a++)for(U c=0;c<C;c++)for(U y=0;y<C;y++)K[(a*C+c)*C+y]=double(b.B[y])/b.d;
  for(const auto &kv:b.oldmodel){const BRow*r=&kv.second;double*v=K+(U(r->a)*C+r->b)*C;
   if(r->mode!=1){double g=double(r->g)/b.G,remain=double(b.G-r->g)/b.G;for(U y=0;y<C;y++)v[y]*=remain;if(r->mode==0)v[r->y]+=g;
    else for(U i=0;i<r->payload->size();i+=2)v[(*r->payload)[i]]+=double((*r->payload)[i+1])/b.G;}
   else for(U y=0;y<C;y++)v[y]=double((*r->payload)[y])/b.Q;
  }
 }
 int advance(double*H,double*L,U cap,U&count,double seconds){
  if(!H||!L||!cap||muln(muln(cap,C),C)>SIZE_MAX/sizeof(double)||muln(cap,C)>SIZE_MAX/sizeof(double))return -1;
  count=0;auto start=std::chrono::steady_clock::now();
  while(next>0&&count<cap){
   if(seconds>=0&&std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=seconds)return 2;
   U j=U(--next);auto n=B.N[j];if(n.kind==0)continue;
   double *ell=adj.data()+j*C;bool active=false;
   for(U y=0;y<C;y++){if(ell[y]<0.||!std::isfinite(ell[y]))throw std::domain_error("nonfinite/nonpositive adjoint");active|=ell[y]>0.;}
   if(!active){if(n.kind==1)done.zero_product_nodes++;continue;}
   if(n.kind==2){done.sum_nodes++;
    for(U i=n.begin;i<n.begin+n.count;i++){
     auto t=B.E[i];double*a=adj.data()+U(t.a)*C;
     for(U y=0;y<C;y++)a[y]+=w[i]*ell[y];
    }continue;
   }
   // All outgoing adjoints to lower DAG nodes; repeated references accumulate.
   double*h=H+count*C*C,*l=L+count*C;std::fill(h,h+C*C,0.);std::copy(ell,ell+C,l);
   long double base=0.;for(U y=0;y<C;y++)base+=static_cast<long double>(ell[y])*B.B[y]/B.d;
   for(U k=0;k<R;k++){
    auto r=rows[k].rule;long double z=0.;
    if(r->mode!=1){long double g=static_cast<long double>(r->g)/B.G,remain=static_cast<long double>(B.G-r->g)/B.G;z=remain*base;if(r->mode==0)z+=g*ell[r->y];
     else for(U i=0;i<r->payload->size();i+=2)z+=static_cast<long double>((*r->payload)[i+1])*ell[(*r->payload)[i]]/B.G;}
    else for(U y=0;y<C;y++)z+=static_cast<long double>(ell[y])*(*r->payload)[y]/B.Q;
    proj[k]=z;
   }
   for(U i=n.begin;i<n.begin+n.count;i++){
    auto t=B.E[i];const double*a=q.data()+U(t.a)*C,*b=q.data()+U(t.b)*C;double*aa=adj.data()+U(t.a)*C,*bb=adj.data()+U(t.b)*C;
    double v=w[i];long double A=0.,D=0.;
    for(U x=0;x<C;x++){A+=a[x];D+=b[x];double z=v*a[x];for(U y=0;y<C;y++)h[x*C+y]+=z*b[y];}
    std::fill(ma.begin(),ma.end(),D);std::fill(mb.begin(),mb.end(),A);
    std::fill(ca.begin(),ca.end(),0.);std::fill(cb.begin(),cb.end(),0.);
    for(U k=0;k<R;k++){
     const auto&p=rows[k].p;
     if(!p.grouped())for(auto x:p.edges){ma[x.first]-=b[x.second];mb[x.second]-=a[x.first];ca[x.first]+=proj[k]*b[x.second];cb[x.second]+=proj[k]*a[x.first];}
     else for(auto r:p.rect){long double aa0=0.,bb0=0.;
      for(U x=0;x<r.an;x++)aa0+=a[p.labels[r.ao+x]];
      for(U y=0;y<r.bn;y++)bb0+=b[p.labels[r.bo+y]];
      for(U x=0;x<r.an;x++){U u=p.labels[r.ao+x];ma[u]-=bb0;ca[u]+=proj[k]*bb0;}
      for(U y=0;y<r.bn;y++){U v0=p.labels[r.bo+y];mb[v0]-=aa0;cb[v0]+=proj[k]*aa0;}
     }
     done.sparse_adjoint_rows+=p.products;
    }
    for(U y=0;y<C;y++){
     // True residual default mass is nonnegative. FP-only clamp of
     // roundoff; never authority for a paid candidate or exact law.
     if(ma[y]<0.){ma[y]=0.;done.round_clamps++;}if(mb[y]<0.){mb[y]=0.;done.round_clamps++;}
     aa[y]+=double(v*(base*ma[y]+ca[y]));bb[y]+=double(v*(base*mb[y]+cb[y]));
    }
    done.terms++;done.outer_products++;
   }
   count++;done.product_nodes++;
  }
  return next==0?0:1;
 }
};
extern "C" void* bca_io_create(void*h,double*K,U Kcap,U memory,IOPlan*p,int*status)noexcept{
 try{if(!h||!p||!status)return nullptr;*status=-1;auto q=std::make_unique<IOHandle>(*static_cast<BHandle*>(h),K,Kcap,memory);*p=q->plan;*status=0;return q.release();}
 catch(const std::length_error&){*status=2;}catch(const std::bad_alloc&){*status=-2;}catch(...){*status=-3;}return nullptr;
}
extern "C" void bca_io_free(void*h)noexcept{delete static_cast<IOHandle*>(h);}
extern "C" int bca_io_next(void*h,double*H,double*L,U cap,double sec,U*count,IORun*s)noexcept{
 try{if(!h||!count||!s)return -1;auto&q=*static_cast<IOHandle*>(h);int rc=q.advance(H,L,cap,*count,sec);*s=q.done;return rc;}
 catch(...){return -3;}
}

