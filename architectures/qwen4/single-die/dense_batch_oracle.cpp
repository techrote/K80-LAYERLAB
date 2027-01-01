// Independent dense scalar oracle for packed Q8_0 batched fixture. No CUDA.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <vector>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
static double scale(const uint8_t*p){unsigned v=p[0]|(unsigned(p[1])<<8),e=(v>>10)&31,m=v&1023;double x=e==31?std::numeric_limits<double>::quiet_NaN():e?std::ldexp(double(1024+m),int(e)-25):std::ldexp(double(m),-24);return v&32768?-x:x;}
static int q(uint8_t v){return v<128?int(v):int(v)-256;}
static std::vector<uint8_t> read(const char*p,size_t n){std::vector<uint8_t>b(n);std::ifstream f(p,std::ios::binary);if(!f.read((char*)b.data(),n)||f.peek()!=EOF)throw std::runtime_error("bad input extent");return b;}
int main(int argc,char**argv)try{if(argc!=7)return 2;unsigned nb=std::stoul(argv[1]),rows=std::stoul(argv[2]),batch=std::stoul(argv[3]);if(!nb||nb>256||!rows||rows>262144||(batch!=2&&batch!=4))return 3;size_t stride=nb*34u;
 auto w=read(argv[4],stride*rows),x=read(argv[5],stride*batch);std::vector<double> out(size_t(rows)*batch);
 for(unsigned t=0;t<batch;t++)for(unsigned r=0;r<rows;r++){double sum=0;const auto*wr=w.data()+r*stride;const auto*xc=x.data()+t*stride;for(unsigned b=0;b<nb;b++){const auto*wb=wr+34*b;const auto*xb=xc+34*b;double wd=scale(wb),xd=scale(xb);if(!std::isfinite(wd)||!std::isfinite(xd)){sum=std::numeric_limits<double>::quiet_NaN();break;}for(unsigned j=0;j<32;j++)sum+=(wd*q(wb[j+2]))*(xd*q(xb[j+2]));}out[size_t(t)*rows+r]=sum;}
 std::ofstream f(argv[6],std::ios::binary);if(!f.write((const char*)out.data(),out.size()*sizeof(double)))return 4;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 5;}


