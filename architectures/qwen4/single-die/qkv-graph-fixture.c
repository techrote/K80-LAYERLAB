#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
int main(int argc,char **argv){
 if(argc!=2)return 2;
 enum{nb=64,rows=12288,xb=nb*34,wb=rows*xb};
 struct ggml_context * ctx=ggml_init((struct ggml_init_params){40*1024*1024,NULL,false});
 if(!ctx)return 3;
 struct ggml_tensor * w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,2048,rows);
 struct ggml_tensor * x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,1);
 ggml_set_name(w,"blk.0.attn_qkv_gate.weight");
 struct ggml_tensor * out=ggml_mul_mat(ctx,w,x);
 struct ggml_cgraph * g=ggml_new_graph(ctx);
 ggml_build_forward_expand(g,out);
 unsigned char * wp=w->data;float * xp=x->data;float ref[rows];
 for(int b=0;b<nb*rows;b++){wp[b*34]=0;wp[b*34+1]=0x3c;for(int k=2;k<34;k++)wp[b*34+k]=(unsigned char)((b*13+k*7)%31-15);}
 for(int j=0;j<2048;j++)xp[j]=(float)((j*7)%17-8);
 struct ggml_threadpool_params tp=ggml_threadpool_params_default(2);
 struct ggml_threadpool * pool=ggml_threadpool_new(&tp);
 if(!pool)return 4;
 struct ggml_cplan plan=ggml_graph_plan(g,2,pool);
 fprintf(stderr,"plan work=%zu x-type=%d output-type=%d contiguous=%d/%d/%d\n",plan.work_size,x->type,out->type,ggml_is_contiguous(w),ggml_is_contiguous(x),ggml_is_contiguous(out));plan.work_data=malloc(plan.work_size);if(!plan.work_data)return 5;
 for(int i=0;i<6;i++){
   if(i==2)wp[2]+=7;
   if(i==3)xp[5]+=1;
   if(i==4){ggml_threadpool_free(pool);pool=ggml_threadpool_new(&tp);plan.threadpool=pool;}
   plan.use_ref=true;
   if(ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS)return 6;
   memcpy(ref,out->data,sizeof(ref));
   plan.use_ref=false;
   if(ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS)return 7;
   float maxerr=0;for(int j=0;j<rows;j++){float e=fabsf(ref[j]-((float*)out->data)[j]);if(e>maxerr)maxerr=e;if(e>1e-3f+1e-4f*fabsf(ref[j]))return 8;}
   fprintf(stderr,"graph fixture=%d maxerr=%g rows=%d\n",i,(double)maxerr,rows);
 }
 ggml_threadpool_free(pool);free(plan.work_data);ggml_free(ctx);
 puts("PASS checked actual QKV0 ggml graph fixture");return 0;
}
