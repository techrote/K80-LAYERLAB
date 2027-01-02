#include "q8q8_batch4_contract.hpp"
#include <vector>
#include <array>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstring>
using namespace layerlab::kepler;
static unsigned checks=0;
static void need(bool ok){++checks;if(!ok)throw std::runtime_error("assertion failed");}
static unsigned u16(const uint8_t*p){return p[0]|(unsigned(p[1])<<8);}
static int q(unsigned v){v&=255;return v<128?int(v):int(v)-256;}
static float hf(unsigned b){unsigned e=(b>>10)&31,m=b&1023;if(e==31)return std::numeric_limits<float>::quiet_NaN();float v=e?std::ldexp(float(1024+m),int(e)-25):std::ldexp(float(m),-24);return b&32768?-v:v;}
static void fill(uint8_t*p,unsigned n,unsigned seed){
 const unsigned scales[]={0,1,0x1800,0x2400,0x2c00,0xa000,0x3000};
 for(unsigned b=0;b<n;b++){unsigned s=scales[(b+seed)%7];p[b*34]=uint8_t(s);p[b*34+1]=uint8_t(s>>8);for(unsigned k=0;k<32;k++){seed=1664525u*seed+1013904223u;p[b*34+k+2]=uint8_t(seed>>24);}}
}
// Independent dense dequantized oracle, not grouped integer math.
static double dense(const uint8_t*w,const uint8_t*x,unsigned nb){
 double out=0;for(unsigned b=0;b<nb;b++){double a=hf(u16(w+b*34)),d=hf(u16(x+b*34));if(!std::isfinite(a)||!std::isfinite(d))return std::numeric_limits<double>::quiet_NaN();for(unsigned j=0;j<32;j++)out+=(a*q(w[b*34+2+j]))*(d*q(x[b*34+2+j]));}return out;
}
// CPU emulation of candidate packed reuse and accumulation order.
static std::array<float,4> grouped(const uint8_t*w,const uint8_t*x,unsigned nb,unsigned batch){
 std::array<std::array<float,32>,4> sums{};std::array<std::array<bool,32>,4> bad{};
 for(unsigned base=0;base<nb;base+=8)for(unsigned g=0;g<8;g++){
  unsigned b=base+g;if(b>=nb)continue;int dot[4][4]={};
  for(unsigned sub=0;sub<4;sub++)for(unsigned k=0;k<4;k++){
   unsigned off=b*34+2+sub*8+k*2,wp=u16(w+off);int lo=q(wp),hi=q(wp>>8);
   for(unsigned t=0;t<batch;t++){unsigned xp=u16(x+t*nb*34+off);dot[t][sub]+=lo*q(xp)+hi*q(xp>>8);}
  }
  for(unsigned t=0;t<batch;t++){float wd=hf(u16(w+b*34)),xd=hf(u16(x+(t*nb+b)*34));if(!std::isfinite(wd)||!std::isfinite(xd))bad[t][g*4]=true;else sums[t][g*4]+=float((dot[t][0]+dot[t][2])+(dot[t][1]+dot[t][3]))*(wd*xd);}
 }
 std::array<float,4> out{};
 for(unsigned t=0;t<batch;t++){for(unsigned s=16;s;s>>=1)for(unsigned l=0;l<s;l++){sums[t][l]+=sums[t][l+s];bad[t][l]=bad[t][l]||bad[t][l+s];}out[t]=bad[t][0]?std::numeric_limits<float>::quiet_NaN():sums[t][0];}return out;
}
static void shape(unsigned nb,unsigned rows,unsigned batch){
 std::size_t stride=nb*34u;std::vector<uint8_t>w(stride*rows),x(stride*batch);std::vector<float>out(rows*batch);
 BatchQ8Plan p{};need(batch_q8_plan(nb,rows,batch,w.size(),x.size(),out.size()*4,(uintptr_t)w.data(),(uintptr_t)x.data(),(uintptr_t)out.data(),p));need(p.grid_x==(rows+3)/4); auto warm=batch_q8_budget(p,true,true), cold=batch_q8_budget(p,false,false),changed=batch_q8_budget(p,true,false);need(warm.weight_snapshot_bytes==w.size()&&warm.weight_upload_bytes==0&&warm.activation_upload_bytes==x.size()&&warm.output_download_bytes==out.size()*4&&warm.oracle_values==out.size()&&warm.launches==1);need(cold.weight_snapshot_bytes==0&&cold.weight_upload_bytes==w.size()&&cold.launches==1);need(changed.weight_snapshot_bytes==w.size()&&changed.weight_upload_bytes==w.size()&&changed.launches==1);
 for(unsigned t=0;t<batch;t++)fill(x.data()+t*stride,nb,113+t*19);
 float maxerr=0;
 for(unsigned r=0;r<rows;r++){auto*wr=w.data()+r*stride;fill(wr,nb,71+r);auto got=grouped(wr,x.data(),nb,batch);for(unsigned t=0;t<batch;t++){double ref=dense(wr,x.data()+t*stride,nb);float err=float(std::abs(ref-got[t]));maxerr=std::max(maxerr,err);need(std::isfinite(got[t])&&err<=1e-3+1e-4*std::abs(ref));}}
 x[stride]=0;x[stride+1]=0x7e;auto a=grouped(w.data(),x.data(),nb,batch);for(unsigned t=0;t<batch;t++)need(t==1?!std::isfinite(a[t]):std::isfinite(a[t]));
 w[0]=0;w[1]=0x7c;a=grouped(w.data(),x.data(),nb,batch);for(unsigned t=0;t<batch;t++)need(!std::isfinite(a[t]));
 std::cout<<"nb="<<nb<<" rows="<<rows<<" batch="<<batch<<" max_abs="<<maxerr<<" shared="<<p.shared_bytes<<"\n";
}
int main(){BatchQ8Plan p{1,2,3,4,5,6},old=p;need(!batch_q8_plan(64,12288,1,26738688,2176,49152,2,2,4,p));need(!batch_q8_plan(0,1,2,0,0,8,2,2,4,p));need(!batch_q8_plan(257,1,4,0,0,16,2,2,4,p));need(!batch_q8_plan(1,262145,4,0,0,0,2,2,4,p));need(!batch_q8_plan(1,1,2,34,67,8,2,2,4,p));need(!batch_q8_plan(1,1,2,34,68,8,3,2,4,p));need(p.weight_bytes==old.weight_bytes&&p.activation_bytes==old.activation_bytes&&p.output_bytes==old.output_bytes&&p.shared_bytes==old.shared_bytes&&p.grid_x==old.grid_x&&p.batch==old.batch);
 for(unsigned b:{2u,4u}){shape(1,1,b);shape(7,3,b);shape(9,5,b);shape(256,260,b);shape(64,12288,b);}
 std::cout<<"BATCH_Q8_CPU_PASS checks="<<checks<<"\n";}


