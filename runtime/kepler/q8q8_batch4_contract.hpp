#pragma once
#include <cstdint>
#include <cstddef>
namespace layerlab::kepler{
struct BatchQ8Budget{std::size_t weight_snapshot_bytes,weight_upload_bytes,activation_upload_bytes,output_download_bytes,oracle_values;unsigned launches;};
struct BatchQ8Plan{std::size_t weight_bytes,activation_bytes,output_bytes,shared_bytes;unsigned grid_x,batch;};
inline bool batch_q8_plan(unsigned nb,unsigned rows,unsigned batch,std::size_t wb,std::size_t xb,std::size_t ob,std::uintptr_t w,std::uintptr_t x,std::uintptr_t out,BatchQ8Plan&p){
 if(!nb||nb>256||!rows||rows>262144||(batch!=2&&batch!=4)||!w||!x||!out||(w&1)||(x&1)||(out&3))return false;
 std::size_t row=std::size_t(nb)*34,pad=((17u*nb+1u)&~1u)*2u;
 BatchQ8Plan n{std::size_t(rows)*row,batch*row,std::size_t(batch)*rows*4,batch*(pad+std::size_t(nb)*4),(rows+3u)/4u,batch};
 if(wb!=n.weight_bytes||xb!=n.activation_bytes||ob!=n.output_bytes||n.shared_bytes>49152)return false;
 p=n;return true;
}
 // Only call with a plan returned by batch_q8_plan and after independently
 // validating the complete resident weight snapshot. Cold or changed weights
 // pay one full upload, warm unchanged pay one full snapshot scan, never zero.
 inline BatchQ8Budget batch_q8_budget(const BatchQ8Plan&p,bool resident,bool snapshot_matches){
  return {resident?p.weight_bytes:std::size_t(0),(!resident||!snapshot_matches)?p.weight_bytes:std::size_t(0),p.activation_bytes,p.output_bytes,p.output_bytes/4,1};
 }
}
