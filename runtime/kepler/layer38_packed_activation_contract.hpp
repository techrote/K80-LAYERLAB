#pragma once
#include <cstddef>
namespace layerlab::kepler {
struct Layer38PackExtents {size_t gate,up,down,packed_input,slots,scratch,scratch_status,packed_routes,output,output_status;};
inline bool layer38_pack_plan(unsigned banks,unsigned routes,const unsigned* slots,Layer38PackExtents e){
 if(routes!=8||banks<routes||banks>256||!slots)return false;
 bool seen[256]{};for(unsigned i=0;i<routes;++i){if(slots[i]>=banks||seen[slots[i]])return false;seen[slots[i]]=true;}
 return e.gate==size_t(banks)*860160&&e.up==size_t(banks)*860160&&e.down==size_t(banks)*1114112&&e.packed_input==2336&&e.slots==32&&e.scratch==16384&&e.scratch_status==16384&&e.packed_routes==4352&&e.output==65536&&e.output_status==65536;
}
} // namespace layerlab::kepler
