__global__ void mast_vote(const float*y,float*ans,int n){
 int j=threadIdx.x;if(j>=4)return;
 float a=0;for(int i=0;i<n*3;i++)a+=y[i*4+j];
 ans[j]=a/(3*n);
}
__global__ void mast_expand(float*x,int n){
 int j=blockIdx.x*blockDim.x+threadIdx.x;
 if(j<(n-1)*16)x[(1+j/16)*28+j%16]=x[j%16];
}
template<class Run>void mast_eval(const char*name,int n,float*x,float*y,Run run){
 Device<float> a(Ntest*4);cudaEvent_t start,stop;
 CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
 auto call=[&](int i){run(i);mast_vote<<<1,32>>>(y+i*n*K,a.get()+4*i,n);};
 for(int i=0;i<12;i++)call(i);
 CUDA_CHECK(cudaDeviceSynchronize());
 std::vector<double> gpu,host;
 for(int i=0;i<Ntest;i++){
  auto t=std::chrono::steady_clock::now();
  CUDA_CHECK(cudaEventRecord(start));call(i);CUDA_CHECK(cudaEventRecord(stop));CUDA_CHECK(cudaEventSynchronize(stop));
  host.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());
  float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));gpu.push_back(1000*ms);
 }
 for(auto* v:{&gpu,&host}){
  sort(v->begin(),v->end());printf("latency %s %s %.3f %.3f %.3f %.3f %ld\n",name,v==&gpu?"device":"sync",(*v)[127],(*v)[243],(*v)[253],v->back(),long(std::count_if(v->begin(),v->end(),[](double x){return x>100;})));
 }
 std::vector<float> out(Ntest*4);a.download(out.data(),out.size());auto &m=mast();
 double err[3]{},mae[3]{},one[4]{};
 auto &v=m.rows[2];
 for(int i=0;i<Ntest;i++){
  auto &r=v[i*v.size()/Ntest];
  for(int j=0;j<4;j++){
   double u=m.mean[16+j]+m.scale[16+j]*(out[i*4+j]-.5);
   double p[]={u,m.mean[16+j],r.a[20+j]};
   for(int h=0;h<3;h++){
    double d=p[h]-r.a[16+j];mae[h]+=fabs(d);err[h]+=d*d;
    if(h==0)one[j]+=d*d;
   }
  }
 }
 for(int h=0;h<3;h++)printf("score %s %.5f %.5f\n",h==0?name:h==1?"mean":"hold",sqrt(err[h]/(4*Ntest)),mae[h]/(4*Ntest));
 for(auto u:one)printf(" %.5f",sqrt(u/Ntest));puts("");
 float *buf;CUDA_CHECK(cudaMallocHost(&buf,20*sizeof(float)));
 std::vector<double> io;
 int count=std::getenv("ALL_MAST")?int(v.size()):Ntest;
 double abs_error=0,sq_error=0;
 for(int i=-8;i<count;i++){
  auto &r=v[std::max(i,0)*v.size()/count];
  auto t=std::chrono::steady_clock::now();
  for(int j=0;j<16;j++)buf[j]=.5+(r.a[j]-m.mean[j])/m.scale[j];
  CUDA_CHECK(cudaMemcpyAsync(x,buf,16*sizeof(float),cudaMemcpyHostToDevice));
  if(n>1)mast_expand<<<4,256>>>(x,n);
  call(0);
  CUDA_CHECK(cudaMemcpyAsync(buf+16,a.get(),4*sizeof(float),cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaStreamSynchronize(0));
  for(int j=0;j<4;j++)buf[16+j]=m.mean[16+j]+m.scale[16+j]*(buf[16+j]-.5);
  if(i>=0)io.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());
  if(i>=0)for(int j=0;j<4;j++){
   double d=buf[16+j]-r.a[16+j];abs_error+=fabs(d);sq_error+=d*d;
  }
  if(!std::isfinite(buf[16]))throw std::runtime_error("output");
 }
 sort(io.begin(),io.end());
 printf("roundtrip %s %.3f %.3f %.3f %.3f %ld\n",name,io[(count-1)/2],io[(count*95-1)/100],io[(count*99-1)/100],io.back(),long(std::count_if(io.begin(),io.end(),[](double t){return t>100;})));
 printf("all %s %d mae %.4f rmse %.4f\n",name,count,abs_error/(4*count),sqrt(sq_error/(4*count)));
 CUDA_CHECK(cudaFreeHost(buf));
 cudaEventDestroy(start);cudaEventDestroy(stop);
}
int mast_small(){
 for(int id:{3,4}){
  Runner r(1,id);Ring data(1);double best=1e99;
  if(std::getenv("LOAD_MAST")){
   std::ifstream f(std::string(names[id])+".bin",std::ios::binary);
   if(!f.read((char*)&r.best,sizeof(Net)))throw std::runtime_error("baseline checkpoint");
  }else for(int e=1;e<=Epochs;e++){
   r.train(data.data(e,Ntrain),e);double q=r.evaluate(data.data(101,Nval)).score();
   if(q<best){r.capture();best=q;}
   printf("val %s %d %.6f\n",names[id],e,q);
  }
  r.restore();if(!std::getenv("LOAD_MAST")){
   std::ofstream file(std::string(names[id])+".bin",std::ios::binary);
   file.write((char*)&r.best,sizeof(Net));
  }
  auto test=data.data(201,Ntest);r.x.upload(test.data(),test.size());
  mast_eval(names[id],1,r.x.get(),r.out.get(),[&](int i){r.action(i,false);});
 }
 return 0;
}
