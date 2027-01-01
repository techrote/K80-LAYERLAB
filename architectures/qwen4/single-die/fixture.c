#include <windows.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define K80_STANDALONE_FIXTURE
#include "k80-single.h"
int main(int argc,char **argv){
 if(argc!=2)return 2;
 enum{nb=256,rows=260,xb=nb*34,wb=rows*xb};
 static unsigned char w[wb],x[xb];
 static float out[rows]; int owner=1,owner2=2;
 for(int b=0;b<nb*rows;b++){w[b*34]=0;w[b*34+1]=0x3c;for(int k=2;k<34;k++)w[b*34+k]=(unsigned char)((b*13+k*7)%31-15);}
 for(int b=0;b<nb;b++){x[b*34]=0;x[b*34+1]=0x3c;for(int k=2;k<34;k++)x[b*34+k]=(unsigned char)((b*7+k*3)%17-8);}
 for(int i=0;i<8;i++){
  if(i==3)w[2]++;
  if(i==4)x[3]++;
  const void * key=i==0?NULL:i>=6?&owner2:&owner;
  if(i==7)k80_release_owner(&owner2);
  if(!k80_q8_gpu(key,argv[1],w,x,out,nb,rows))return 3;
  double start=k80_ms();
  for(int j=0;j<rows;j++){int ref=0;for(int b=0;b<nb;b++)for(int k=2;k<34;k++)ref+=(signed char)w[j*xb+b*34+k]*(signed char)x[b*34+k];if(out[j]!=(float)ref){fprintf(stderr,"mismatch %d %d %g %d\n",i,j,out[j],ref);return 4;}}
  fprintf(stderr,"fixture iteration=%d exact_rows=%d oracle_ms=%.3f\n",i,rows,k80_ms()-start);
 }
 k80_release_owner(&owner2);puts("PASS 2080 exact rows, cold/warm/mutation/owner switch/release");return 0;
}
