// Included in namespace chaos.
struct Mast {
 struct Row{int id;float a[24];};
 static_assert(sizeof(Row)==100);
 std::vector<Row> rows[3];
 double mean[20]{},scale[20]{};
 Mast(){
  std::ifstream file("series",std::ios::binary);Row r;
  std::vector<Row> all;std::vector<int> shots;
  while(file.read((char*)&r,sizeof(r))){all.push_back(r);if(shots.empty()||shots.back()!=r.id)shots.push_back(r.id);}
  int n=shots.size();if(n<10)throw std::runtime_error("too few shots");
  for(auto &v:all)rows[v.id<shots[7*n/10]?0:v.id<shots[85*n/100]?1:2].push_back(v);
  for(auto &g:rows)printf("split %d %d %zu\n",g.front().id,g.back().id,g.size());
  for(int j=0;j<20;j++){
   for(auto &v:rows[0])mean[j]+=v.a[j]/double(rows[0].size());
   for(auto &v:rows[0])scale[j]+=std::pow(v.a[j]-mean[j],2)/rows[0].size();
   scale[j]=std::max(1.e-9,6*sqrt(scale[j]));
   printf("norm %d %.6g %.6g\n",j,mean[j],scale[j]);
  }
 }
 std::vector<float> data(int seed,int count,int n){
  int part=seed==201?2:seed==101?1:0;auto &v=rows[part];std::mt19937 gen(83155+seed);
  std::vector<float> a(count*n*28);
  for(int i=0;i<count;i++){
   auto &r=v[part?i*v.size()/count:gen()%v.size()];
   for(int c=0;c<n;c++)for(int j=0;j<28;j++){
    int k=j<16?j:16+j%4;
    a[(i*n+c)*28+j]=.5+(r.a[k]-mean[k])/scale[k];
   }
  }
  return a;
 }
};
inline Mast& mast(){static Mast m;return m;}
