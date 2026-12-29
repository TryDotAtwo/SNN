// Regression for a paid lookup that no possible warm observation can repay.
// Both actions have identical prior mean. In each possible scenario one
// invocation tells which is better. The arbitrary time unit is irrelevant.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace study {
using std::vector;
using A=uint64_t;
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
#include "valuation.hpp"

void check_window(){
    vector<Panel> rows(2,Panel(2));
    for(size_t i=0;i<2;i++){
        rows[i].observe[i]=rows[i].future[i]=1;
        rows[i].observe[1-i]=rows[i].future[1-i]=3;
    }
    Policy policy(rows,2,0);
    auto warm=policy.step(2,true);
    auto short_run=policy.after_start(2,1);
    auto one_warmup=policy.after_start(3,1);
    auto with_room=policy.after_start(3,2);
    require(warm.gain==1 && short_run.gain==0 && one_warmup.gain==0 &&
            with_room.gain==1 && policy.best==2,"cold horizon valuation");
    for(size_t i=0;i<2;i++){
        Policy after(rows,2,0);
        after.see(with_room,rows[i].observe[with_room.action]);
        require(!after.step(1,false).gain && after.choice==i,"terminal policy");
    }
    std::cout<<"ALGEBRAIC_CHECK,"<<warm.gain<<','<<short_run.gain<<','
             <<one_warmup.gain<<','<<with_room.gain<<'\n';
}
}
int main(){study::check_window();}
