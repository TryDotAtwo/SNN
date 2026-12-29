// Diagnostic build only. Counts and gradients use logical cell order.
extern "C" int capacity_mask(const unsigned*);
namespace capacity_probe {
constexpr int N=shape::neurons, P=shape::warps*64, B=256, M=B/2, W=8;
constexpr int ends[W]={2,8,10,18,30,32,50,100};
__host__ __device__ inline unsigned packed(int i){
 int c=i%1920,g=c/64;
 return ((i/1920)*64+32*(g/16)+c%32)*32+g%16+16*((c/32)%2);
}
__global__ void collect(const unsigned*bits,unsigned char*f,int j){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=N)return;
 unsigned b=packed(i);
 int at[]={2,8,10,18,30,32,50,100};
 for(int t=0;t<W;t++){
  auto p=bits+(at[t]-2)*P+(b>>5);
  f[(size_t(t)*B+j)*N+i]=((*p>>(b&31))&1)+((p[P]>>(b&31))&1);
 }
}
__global__ void credit(const half* d,float*sum,float*bytick){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=N)return;
 float total=0;
 for(int t=0;t<T;t++){
  float v=fabsf(__half2float(d[t*N+i]));
  total+=v;
  if(bytick)bytick[t*N+i]=v;
 }
 sum[i]+=total;
}
// Arrange 16 classes x 8 repeats independently for each channel and split.
// Column-major [256,features], each row is an episode. Select the best
// one-bit classifier per cell on training only, including its polarity.
__global__ void features(const unsigned char*f,const int*index,const int*order,
                         const int*group,int n,float*mat,unsigned*stats){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n)return;
 int i=index[j],s=group[j],hist[4][2]={},nz[2]={};
 int spikes=0,minv=2,maxv=0;
 for(int u=0;u<B;u++){
  int k=order[s*B+u];
  int a=f[size_t(k)*N+i];mat[j*B+u]=a;
  if(u<M){
   for(int v=0;v<2;v++)if(a>v){
    nz[v]++;
    for(int b=0;b<4;b++)hist[b][v]+=((u>>(b+3))&1)?1:-1;
   }
  }else{spikes+=a;minv=min(minv,a);maxv=max(maxv,a);}
 }
 int best=-1,bit=0,cut=0,flip=0;
 for(int b=0;b<4;b++)for(int v=0;v<2;v++)if(abs(hist[b][v])>best){
  best=abs(hist[b][v]);bit=b;cut=v;flip=hist[b][v]<0;
 }
 int score=0;
 for(int u=0;u<M;u++)score+=((int(mat[j*B+M+u])>cut)^flip)==((u>>(bit+3))&1);
 stats[i]=spikes|((minv!=maxv)<<10)|(score<<11);
}
__global__ void reduce_roi(const float*mat,const int*off,float*out){
 int i=blockIdx.x,u=threadIdx.x;
 float z=0;
 for(int j=off[i];j<off[i+1];j++)z+=mat[j*B+u];
 out[i*B+u]=z/(off[i+1]-off[i]);
}
__global__ void normalize(float*mat,int n){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j>=n)return;
 float* p=mat+j*B+M;
 float mean=0;
 for(int k=0;k<M;k++)mean+=p[k];
 mean/=M;
 float q=0;
 for(int k=0;k<M;k++){p[k]-=mean;q+=p[k]*p[k];}
 float a=q>0?rsqrtf(q):0;
 for(int k=0;k<M;k++)p[k]*=a;
}
struct Layout {
 std::vector<int> index,group,off;
 Device<int> ids,ch,offset;
 void send(){
  ids.upload(index.data(),index.size());ch.upload(group.data(),group.size());
  offset.upload(off.data(),off.size());
 }
};
void probe_gram(cublasHandle_t h,float*mat,const std::vector<int>&off,const char*what,int tag,int t){
 Device<float> gg(channels*B*B);
 std::vector<float> host(channels*B*B);
 const float one=1,zero=0;
 for(int pass=0;pass<2;pass++){
  for(int s=0;s<channels;s++){
   float* x=mat+B*off[s*D];
   int n=off[(s+1)*D]-off[s*D];
   BLAS_CHECK(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_T,B,B,n,&one,x,B,x,B,&zero,gg.get()+s*B*B,B));
  }
  gg.download(host.data(),host.size());
  double rank=0,cor=0,signal=0,dim=0;
  int correct=0;
  for(int s=0;s<channels;s++){
   auto g=host.data()+s*B*B;
   if(pass){
    double tr=0,q=0;
    for(int a=M;a<B;a++){
     tr+=g[a*B+a];
     for(int b=M;b<B;b++){double x=g[a*B+b];q+=x*x;}
    }
    if(q>0)rank+=tr*tr/q;
    if(tr>1)cor+=sqrt(std::max(0.,(q-tr)/(tr*(tr-1))));
    continue;
   }
   double norm[16]={}, cross[16][16]={};
   for(int a=0;a<M;a++)for(int b=0;b<M;b++){
    if(a/8==b/8)norm[a/8]+=g[a*B+b]/64.;
    cross[a/8][b/8]+=g[a*B+b+M]/64.;
   }
   for(int u=M;u<B;u++){
    int pred=0;double best=1e99;
    for(int k=0;k<16;k++){
     double e=norm[k];for(int l=0;l<8;l++)e-=g[u*B+8*k+l]/4.;
     if(e<best){best=e;pred=k;}
    }
    correct+=pred==(u-M)/8;
   }
   double total=0,between=0;
   for(int a=0;a<16;a++)for(int b=0;b<16;b++)
    between+=cross[a][b]*((a==b?1./16:0)-1./256);
   for(int a=M;a<B;a++){
    total+=g[a*B+a]/double(M);
    for(int b=M;b<B;b++)total-=g[a*B+b]/double(M*M);
   }
   if(total>0)signal+=between/total;
  }
  if(!pass){
   printf("decode,%d,%d,%s,%.7f,%.7f\n",tag,t,what,correct/double(channels*M),signal/channels);
   normalize<<<grid(off.back()),threads>>>(mat,off.back());
  }else printf("rank,%d,%d,%s,%.5f,%.6f\n",tag,t,what,rank/channels,cor/channels);
 }
}

#include "capacity_read.cuh"
__global__ void keep_channel(float*e,const unsigned short*r,int s){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<N&&r[i]/D!=s)for(int t=0;t<T;t++)e[t*N+i]=0;
}
}
void ChaosNative::capacity(int tag){
 using namespace capacity_probe;
 task=tag/100;chaos::load=tag%100;
 auto w=state(); std::vector<float> io(io_size);
 std::ifstream f("out/joint"+std::to_string(tag)+".bin",std::ios::binary);
 f.read((char*)io.data(),io_size*4);read_width_state(f,w);
 if(!f)throw std::runtime_error("weights");
 restore(w);prep();
 auto graph=shape::make_graph();
 Layout all,sample,port;
 std::vector<unsigned> map;
 std::vector<int> types(N);
 std::vector<int> hidden;
 std::vector<int> roff(channels*D+1);
 for(int r=0;r<channels*D;r++){
  roff[r]=r;
  auto q=graph.regions[r];
  all.off.push_back(all.index.size());port.off.push_back(port.index.size());sample.off.push_back(sample.index.size());
  auto logical=[&](int j){
   int nt=q.tiles*128;
   return q.warp*1920+(j<nt?(q.first_tile%12)*128+j:1536+(q.first_pair%6)*64+j-nt);
  };
  for(int j=0;j<q.cells;j++){all.index.push_back(logical(j));all.group.push_back(r/D);}
  for(int j=0;j<32;j++){
   int id=logical((2*j+1)*q.cells/64);
   types[id]|=1;map.push_back(packed(id));sample.index.push_back(id);sample.group.push_back(r/D);
  }
  for(int j=0;j<30;j++){
   types[q.portal_cell+j]|=2;port.index.push_back(q.portal_cell+j);port.group.push_back(r/D);
  }
 }
 roff.back()=channels*D;
 for(auto l:{&all,&sample,&port}){l->off.push_back(l->index.size());l->send();}
 printf("layout,%d,%zu,%zu,%zu\n",tag,all.index.size(),sample.index.size(),port.index.size());
 std::vector<float> data(B*channels*(D+K));
 std::vector<int> order(channels*B);
 std::mt19937 rng(718);
 auto bank=Ring(channels).data(1,32);
 int pos[16];std::fill_n(pos,16,-1);
 for(int i=0;i<32*channels;i++){
  int v=0;for(int j=0;j<4;j++)v|=(bank[i*(D+K)+j]>.5f)<<j;
  pos[v]=i;
 }
 for(int s=0;s<channels;s++)for(int h=0;h<2;h++){
  auto ix=order.data()+s*B+h*M;
  for(int j=0;j<M;j++)ix[j]=h*M+j;
  std::shuffle(ix,ix+M,rng);
  for(int j=0;j<M;j++){
   int k=j/8;
   auto x=data.data()+(ix[j]*channels+s)*(D+K);
   if(pos[k]<0)throw std::runtime_error("missing cue");
   for(int b=0;b<4;b++)x[b]=((k>>b)&1)?(.9f+.1f*(rng()%1000)/1000.f):0;
   std::copy_n(bank.data()+pos[k]*(D+K)+D,K,x+D);
  }
 }
 Device<float> x(data.size()),p(io_size),y(B*channels*K),g(io_size),grad(N);
 Device<int> ord;ord.upload(order.data(),order.size());
 x.upload(data.data(),data.size());p.upload(io.data(),io.size());g.zero();grad.zero();
 if(!std::getenv("CAP_READ"))for(int j=0;j<16;j++){
  joint(j,x.get(),y.get(),p.get(),g.get(),true);
  credit<<<grid(N),threads>>>(a.delta_.get(),grad.get(),nullptr);
 }
 if(!std::getenv("CAP_READ")){
 std::vector<float> mass(N);grad.download(mass.data(),N);
 double tot=0,read=0,portal=0;int alive=0;
 for(int i=0;i<N;i++){
  tot+=mass[i];alive+=mass[i]>0;
  if(types[i]&1)read+=mass[i];else hidden.push_back(i);
  if(types[i]&2)portal+=mass[i];
 }
 std::sort(hidden.begin(),hidden.end(),[&](int i,int j){return mass[i]>mass[j];});
 std::vector<float> sorted=mass;std::sort(sorted.rbegin(),sorted.rend());
 double accum=0;int k90=0;for(float v:sorted){if(accum<.9*tot)k90++;accum+=v;}
 printf("gradient,%d,%d,%d,%.7f,%.7f\n",tag,alive,k90,read/tot,portal/tot);
 // Isolate one channel's loss on the last training sample.
 keep_channel<<<grid(N),threads>>>(a.regional_error_.get(),a.roi_.get(),0);
 a.backward_adaptive({a.tiles_.get(),a.pairs_.get(),a.roi_.get(),a.targets_.get()},T);
 std::vector<int> distance(R,999);
 for(int r=0;r<D;r++)distance[r]=0;
 for(int d=0;d<2;d++)for(int r=0;r<R;r++)if(distance[r]==d)
  for(int j=graph.roi_offsets[r];j<graph.roi_offsets[r+1];j++){
   int s=graph.roi_sources[j];distance[s]=std::min(distance[s],d+1);
  }
 std::vector<double> byroi(R);std::vector<half> tmp(N);
 for(int t=0;t<T;t++){
  CUDA_CHECK(cudaMemcpy(tmp.data(),a.delta_.get()+t*N,N*2,cudaMemcpyDeviceToHost));
  for(int i=0;i<N;i++)byroi[graph.neuron_roi[i]]+=fabs(__half2float(tmp[i]));
 }
 for(int d=0;d<4;d++){
  int n=0,nz=0;double total=0;
  for(int r=0;r<R;r++)if(std::min(distance[r],3)==d){n++;nz+=byroi[r]>0;total+=byroi[r];}
  printf("hops,%d,%d,%d,%d,%.9g\n",tag,d,n,nz,total);
 }
 }
 std::ifstream cal("out/cal"+std::to_string(tag)+".bin",std::ios::binary);
 cal.read((char*)(io.data()+enc_count),(io_size-enc_count)*4);if(!cal)throw std::runtime_error("cal");
 p.upload(io.data(),io.size());
 std::vector<half> head(channels*8192);
 for(int i=0;i<int(head.size());i++)head[i]=__float2half(io[enc_count+(i/8192)*row_io+i%8192]);
 Device<half> hp;hp.upload(head.data(),head.size());
 Device<unsigned> dm;dm.upload(map.data(),map.size());
 io_cache.resize(shape::parameters/2);
 reorder_io<<<grid(shape::parameters/2),threads>>>(a.native_weights(),io_cache.get());
 Device<unsigned> bits(128*P);
 Device<half> ext(128*R);ext.zero();
 auto run=[&](int i,int n){
  inject_io<false><<<grid(R*T),threads>>>(x.get()+i*channels*(D+K),ext.get(),a.weights_.get()+a.input_offset(),p.get(),nullptr,nullptr,nullptr);
  CUDA_CHECK(full_shd::native_inference((const float*)io_cache.get(),a.plan_.get(),a.boxes_.get(),n,ext.get(),bits.get(),
      a.threshold_access_,a.inference_thresholds_.get(),a.leak_access_,a.inference_leaks_.get(),nullptr,true));
 };
 std::vector<unsigned> disabled(P);
 auto block=[&](int i){unsigned b=packed(i);disabled[b/32]|=1u<<(b%32);};
 auto apply=[&](){if(capacity_mask(disabled.data()))throw std::runtime_error("mask");};
 apply();
 if(std::getenv("CAP_READ")){
  Device<unsigned> raw(size_t(M+Ntest)*2*K*P);
  auto test=Ring(channels).data(201,Ntest);
  for(int j=0;j<M+Ntest;j++){
   if(j==M)x.upload(test.data(),test.size());
   run(j<M?j:j-M,T);
   CUDA_CHECK(cudaMemcpyAsync(raw.get()+size_t(j)*2*K*P,bits.get()+8*P,2*K*P*4,cudaMemcpyDeviceToDevice));
   if(j>=M)tensor_io<8><<<channels,256>>>(bits.get()+8*P,dm.get(),p.get(),hp.get(),y.get()+(j-M)*channels*K);
  }
  std::vector<float> resp(Ntest*channels*K);y.download(resp.data(),resp.size());
  auto q=quality(test,resp);
  printf("native,%d,%.7f,%.7f,%.7f\n",tag,q.r2[0],q.exact,q.rmse[0]);
  Blas blas;
  reconstruct(blas,sample,raw.get(),ord.get(),test,pos,bank,tag,"head");
  reconstruct(blas,port,raw.get(),ord.get(),test,pos,bank,tag,"ports");
  reconstruct(blas,all,raw.get(),ord.get(),test,pos,bank,tag,"all");
  return;
 }
 {
  Device<unsigned char> obs(size_t(B)*W*N);
  for(int i=0;i<B;i++){
   run(i,128);
   collect<<<grid(N),threads>>>(bits.get(),obs.get(),i);
  }
  Device<float> mat(size_t(N)*B),pooled(B*channels*D);
  Device<unsigned> stat(N);
  Blas blas;
  std::vector<unsigned> counts(N);
  for(int t=0;t<W;t++){
   for(auto l:{&all,&sample,&port}){
    int n=l->index.size();
    const char* name=l==&all?"all":l==&sample?"head":"ports";
    features<<<grid(n),threads>>>(obs.get()+size_t(t)*B*N,l->ids.get(),ord.get(),l->ch.get(),n,mat.get(),stat.get());
    if(l==&all){
     stat.download(counts.data(),N);
     int active=0,var=0,good=0,seen=0;double total=0;
     for(int id:all.index){
      auto v=counts[id];active+=(v&511)>0;var+=(v>>10)&1;good+=(v>>11)>=96;seen+=((v>>11)>=96)&&(types[id]&1);total+=v&511;
     }
     printf("cells,%d,%d,%d,%d,%d,%d,%.6f\n",tag,ends[t],active,var,good,seen,total/(2.*M*n));
    }
    if(l!=&sample){
     reduce_roi<<<channels*D,B>>>(mat.get(),l->offset.get(),pooled.get());
     probe_gram(blas.get(),pooled.get(),roff,l==&all?"roi":"counts",tag,ends[t]);
    }
    probe_gram(blas.get(),mat.get(),l->off,name,tag,ends[t]);
   }
  }
 }

 auto test=Ring(channels).data(201,Ntest);x.upload(test.data(),test.size());
 std::vector<float> baseline,answer(Ntest*channels*K);
 auto score=[&](const char* name){
  apply();
  int muted=0;for(auto v:disabled)muted+=__builtin_popcount(v);
  for(int i=0;i<Ntest;i++){
   run(i,32);
   tensor_io<8><<<channels,256>>>(bits.get()+8*P,dm.get(),p.get(),hp.get(),y.get()+i*channels*K);
  }
  y.download(answer.data(),answer.size());auto q=quality(test,answer);
  if(baseline.empty())baseline=answer;
  double dev=0;int flips=0;
  for(int j=0;j<int(answer.size());j++){
   double d=answer[j]-baseline[j];dev+=d*d;flips+=(answer[j]>=.5)!=(baseline[j]>=.5);
  }
  printf("ablate,%d,%s,%d,%.7f,%.7f,%.7f,%.7f,%.7f\n",tag,name,muted,q.r2[0],q.rmse[0],q.exact,sqrt(dev/answer.size()),double(flips)/answer.size());
  std::fill(disabled.begin(),disabled.end(),0);
 };
 score("base");score("repeat");
 for(int id:port.index)if(!(types[id]&1))block(id);
 score("hidden_ports");
 for(int i=0;i<N/10;i++)block(hidden[i]);
 score("high10");
 for(int i=0;i<N/10;i++)block(hidden[hidden.size()-1-i]);
 score("low10");
 for(int i=0;i<N/2;i++)block(hidden[hidden.size()-1-i]);
 score("low50");
 std::shuffle(hidden.begin(),hidden.end(),rng);
 for(int i=0;i<N/10;i++)block(hidden[i]);
 score("random10");
 for(int i=0;i<N/2;i++)block(hidden[i]);
 score("random50");
 for(int i:hidden)block(i);
 score("hidden");
 auto isolated=w;
 std::fill_n(isolated.begin()+a.input_offset()-R,R,0.f);
 restore(isolated);prep();
 score("no_incoming");
}
