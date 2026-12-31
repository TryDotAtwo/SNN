#define main app_main
#include "aex_native_ppm_int.cpp"
#undef main
int main(){mt19937 r(61);size_t checks=0;for(int d=0;d<=8;d++){ppm_native::PPM p(20000,d);vector<uint8_t>v;for(int t=0;t<180;t++){auto a=ppm_law(p,v),b=ppm_law_reference(p,v);for(int y=0;y<256;y++){assert(a.at(y)*b.D==b.at(y)*a.D);checks++;}int y=r()%17;v.push_back(y);p.observe(v,t);}}cout<<R"({"checks":)"<<checks<<",\"status\":\"PASS\"}"<<endl;}
