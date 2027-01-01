#pragma once
#include <cstdint>
#include <cstddef>
namespace layerlab::kepler{
struct MixedExpertPlan{
 std::size_t gate_bytes,up_bytes,down_bytes,activation_bytes,slot_bytes,scratch_bytes,scratch_status_bytes,output_bytes,output_status_bytes;
 unsigned gate_grid_x,down_grid_x,grid_y,threads;
};
struct MixedExpertExtents{
 std::size_t gate,up,down,activation,slots,scratch,scratch_status,output,output_status;
};
inline unsigned mixed_block_bytes(unsigned q){switch(q){case 8:return 34;case 12:return 144;case 13:return 176;case 14:return 210;case 23:return 136;default:return 0;}}
inline unsigned mixed_block_elements(unsigned q){return q==8?32:mixed_block_bytes(q)?256:0;}
inline bool mixed_actual_tuple(unsigned g,unsigned u,unsigned d){
 return g==u&&((g==12&&(d==13||d==14))||(g==23&&d==13)||(g==13&&d==14)||(g==14&&d==8));
}
inline bool mixed_plan(unsigned g,unsigned u,unsigned d,unsigned count,unsigned routes,
 const unsigned* local_slots,MixedExpertExtents e,MixedExpertPlan& out){
 if(!mixed_actual_tuple(g,u,d)||!count||count>256||!routes||routes>8||routes>count||!local_slots)return false;
 bool seen[256]{};
 for(unsigned i=0;i<routes;++i){unsigned x=local_slots[i];if(x>=count||seen[x])return false;seen[x]=true;}
 auto bank=[&](unsigned q,unsigned rows,unsigned cols){return std::size_t(count)*rows*(cols/mixed_block_elements(q))*mixed_block_bytes(q);};
 MixedExpertPlan n{bank(g,512,2048),bank(u,512,2048),bank(d,2048,512),2048u*4u,routes*4u,routes*512u*4u,routes*512u*4u,routes*2048u*4u,routes*2048u*4u,128,512,routes,128};
 if(e.gate!=n.gate_bytes||e.up!=n.up_bytes||e.down!=n.down_bytes||e.activation!=n.activation_bytes||e.slots!=n.slot_bytes||e.scratch!=n.scratch_bytes||e.scratch_status!=n.scratch_status_bytes||e.output!=n.output_bytes||e.output_status!=n.output_status_bytes)return false;
 out=n;return true;
}
} // namespace layerlab::kepler

