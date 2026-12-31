#define main bounded_application_main
#include "aex_native_bounded.cpp"
#undef main
Q value(Dy z){Q q{Z(z.m)};if(z.e>=0)q*=Z(1)<<z.e;else q/=Z(1)<<(-z.e);return q;}
bool encloses(I z,const Q&q){return value(z.lo)<=q&&q<=value(z.hi);}
int main(){mt19937_64 r(71);size_t tests=0;for(int i=0;i<3000;i++){
 Z a(r()),b(r()),c(r()),d(r());a=(a+1)<<int(r()%193);b=(b+1)<<int(r()%193);c=(c+1)<<int(r()%193);d=(d+1)<<int(r()%193);
 Q x(a,b),y(c,d);x.canonicalize();y.canonicalize();I A=ir(a,b),B=ir(c,d);assert(encloses(A,x)&&encloses(B,y));assert(encloses(ia(A,B),x+y));assert(encloses(im(A,B),x*y));
 assert((cmp(A.lo,B.lo)>0)==(value(A.lo)>value(B.lo)));assert((cmp(A.hi,B.hi)<0)==(value(A.hi)<value(B.hi)));tests+=6;
 }
 // Edge exponents, discarded tails and all-ones mantissas.
 for(int i=0;i<=130;i++){Dy a{~U(0),10},b{~U(0),10-i};Q z=value(a)+value(b);assert(value(add(a,b,false))<=z&&z<=value(add(a,b,true)));tests++;}
 cout<<R"({"checks":)"<<tests<<",\"status\":\"PASS\"}"<<endl;
}
