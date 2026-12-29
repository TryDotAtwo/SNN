#include <iostream>
#include <fstream>
#include <cassert>
#include <cmath>
using namespace std;
struct Stats{
    double open=0,sat=0,n=0,u=0,a=0,x=0,s=0,z=0;
    void add(float v,float g,double p){
        n++;u+=v;a+=g;open+=v>0.f;sat+=v>=1.f;s+=p;z+=g*p;
    }
    void show(const char* name){
        if(n)cout<<name<<","<<n<<","<<open/n<<","<<sat/n<<","<<u/n<<","<<a/n<<","<<s/n<<","<<z/n<<endl;
    }
};
int main(int argc,char** argv){
    ifstream f(argv[1],ios::binary),g("probe.bin",ios::binary);
    int n;f.seekg(8);f.read((char*)&n,4);
    unsigned row;float u[7000],a[7000];unsigned char b[14000];
    Stats st[6];int seen=0;
    while(g.read((char*)&row,4)){
        assert(row<n);seen++;
        g.read((char*)u,sizeof u);g.read((char*)a,sizeof a);assert(g);
        f.seekg(24+n+row*14000);f.read((char*)b,14000);assert(f);
        for(int j=0;j<(n==1024?96:140);j++){
            double p=1;bool later=false;
            for(int t=49;t>=0;t--){
                int i=t*140+j;int count=b[2*t*140+j]+b[(2*t+1)*140+j];
                int k=min(count,3);
                st[k].add(u[i],a[i],p);
                if(count>=3&&!later){st[4].add(u[i],a[i],p);later=true;}
                if(!later&&count==0)st[5].add(u[i],a[i],p);
                p*=1.-a[i];
            }
        }
    }
    assert(seen==n);
    cout<<"bin,n,open,sat,u,alpha,survival,final_coefficient"<<endl;
    const char* names[]={"zero","one","two","three_plus","last_strong","tail_zero"};
    for(int k=0;k<6;k++)st[k].show(names[k]);
}
