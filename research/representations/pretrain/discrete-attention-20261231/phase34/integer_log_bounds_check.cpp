#include "integer_log_bounds.h"
#include <bits/stdc++.h>
int main(){IntegerLogBounds B(12,12);std::mt19937_64 r(39);size_t n=0;for(int i=0;i<60;i++){mpz_class x((unsigned long)(r()|1));x<<=(r()%142);x+=i;auto a=B.bound(x);mpz_class z;mpz_pow_ui(z.get_mpz_t(),x.get_mpz_t(),B.S);int64_t q=mpz_sizeinbase(z.get_mpz_t(),2)-1;assert(a.first<=q&&q+1<=a.second);n++;}std::cout<<n<<" exact floor log controls PASS\n";}
