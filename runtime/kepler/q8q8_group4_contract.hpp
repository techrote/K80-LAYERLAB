#pragma once
#include <cstddef>
#include <cstdint>
namespace layerlab::kepler {
struct Q8Q8Plan { std::size_t weight_bytes,activation_bytes,output_bytes,shared_bytes; unsigned grid_x; };
inline bool q8q8_plan(unsigned nb,unsigned rows,std::size_t weight_bytes,std::size_t activation_bytes,
                     std::size_t output_bytes,std::uintptr_t w,std::uintptr_t x,std::uintptr_t out,Q8Q8Plan& p){
    if(!nb||nb>256||!rows||rows>262144||!w||!x||!out||(w&1)||(x&1)||(out&3))return false;
    std::size_t row=std::size_t(nb)*34;
    Q8Q8Plan n{std::size_t(rows)*row,row,std::size_t(rows)*4,
        std::size_t(((17u*nb+1u)&~1u))*2u+std::size_t(nb)*4u,(rows+3u)/4u};
    if(weight_bytes!=n.weight_bytes||activation_bytes!=n.activation_bytes||output_bytes!=n.output_bytes)return false;
    p=n;return true;
}
}
