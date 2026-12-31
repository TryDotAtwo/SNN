#pragma once
#include <gmpxx.h>
#include <vector>
#include <cstdint>
#include <cassert>
#include <string>
#include <algorithm>
struct IntegerLogBounds{
 int p,F;int64_t S;std::vector<int64_t>L;__int128 lo=0,hi=0;
 IntegerLogBounds(int p0=12,int F0=12):p(p0),F(F0),S(int64_t(1)<<F),L((1<<p)+1){
  assert(p>=2&&p<=16&&F>=1&&F<=20);
  for(unsigned long m=1UL<<(p-1);m<=1UL<<p;m++){mpz_class z;mpz_ui_pow_ui(z.get_mpz_t(),m,S);L[m]=(int64_t)mpz_sizeinbase(z.get_mpz_t(),2)-1-(int64_t)(p-1)*S;}
 }
 std::pair<int64_t,int64_t> bound(const mpz_class&x)const{
  assert(x>0);int64_t b=(int64_t)mpz_sizeinbase(x.get_mpz_t(),2)-1;mpz_class u=x;int64_t shift=b-(p-1);if(shift>=0)u>>=shift;else u<<=-shift;unsigned long m=u.get_ui();assert(m>=1UL<<(p-1)&&m<1UL<<p);
  return {b*S+L[m],b*S+L[m+1]+1};
 }
 void append(const mpz_class&n,const mpz_class&d){auto a=bound(n),b=bound(d);lo+=(__int128)b.first-a.second;hi+=(__int128)b.second-a.first;}
 static std::string str(__int128 x){if(!x)return"0";bool neg=x<0;if(neg)x=-x;std::string s;while(x){s+=char('0'+x%10);x/=10;}if(neg)s+='-';std::reverse(s.begin(),s.end());return s;}
};
