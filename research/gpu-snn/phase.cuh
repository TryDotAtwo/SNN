#pragma once
// Only compiled for the explicit --phase audit. All fields are 32-bit
// integers. The host checks the two counter bounds before launching.
namespace relay_timing {
struct Moment {
    unsigned last, fresh, held, empty, regress, distinct_spikes, used_spikes;
    unsigned on_time, same_step, future, peak_gen, peak_tick, peak_count, max_age;
    __device__ __forceinline__ void add(unsigned word, unsigned tick) {
        const unsigned id=word>>5, count=word&31u;
        empty += id==0;
        fresh += id>last;
        held += id==last && id;
        regress += id<last;
        distinct_spikes += id>last ? count : 0;
        used_spikes += count;
        last=id;
        // Generation id has the preceding step's spikes. At tick t the
        // single-step contract demands id=t. Generation zero is silent.
        on_time += id==tick ? count : 0;
        same_step += id==tick+1 ? count : 0;
        future += id>tick+1 ? count : 0;
        if(count){
            if(!peak_count || int(id)-int(tick)>int(peak_gen)-int(peak_tick)){
                peak_gen=id;peak_tick=tick;peak_count=count;
            }
            if(id<tick && tick-id>max_age)max_age=tick-id;
        }
    }
};
static_assert(sizeof(Moment)==14*sizeof(unsigned));
}
