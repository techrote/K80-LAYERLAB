// CPU-only metadata witness for a narrowly defined candidate; no tensor data,
// model file, compute dispatch, backend change or inference.
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <array>
#include <cstdint>
using T=ggml_tensor;
constexpr int W=2048,F=512,E=256,K=8;
bool shape(const T* t,int64_t a,int64_t b=1,int64_t c=1,int64_t d=1){
 return t&&t->ne[0]==a&&t->ne[1]==b&&t->ne[2]==c&&t->ne[3]==d;
}
bool canonical(const T* t){
 if(!t||t->ne[0]<=0||t->ne[1]<=0||t->ne[2]<=0||t->ne[3]<=0)return false;
 return t->nb[0]==ggml_type_size(t->type)&&t->nb[1]==ggml_row_size(t->type,t->ne[0])&&
   t->nb[2]==t->nb[1]*size_t(t->ne[1])&&t->nb[3]==t->nb[2]*size_t(t->ne[2]);
}
bool op(const T* t,ggml_op code){return t&&t->op==code;}
bool no_extra(const T* t,int from){for(int i=from;i<GGML_MAX_SRC;++i)if(t->src[i])return false;return true;}
struct Chain{
 ggml_context* ctx=nullptr;
 T *input=nullptr,*gate_w=nullptr,*up_w=nullptr,*down_w=nullptr,*probs=nullptr,*ids=nullptr,*weights=nullptr;
 T *gate=nullptr,*up=nullptr,*act=nullptr,*down=nullptr,*weighted=nullptr,*out=nullptr;
 std::array<T*,K> views{};
};
Chain make(ggml_context* ctx,bool host){
 Chain g{};g.ctx=ctx;
 ggml_set_compute_type(ctx,GGML_TYPE_BF16);
 g.input=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,W,1);
 auto *router=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,W,E);
 auto *logits=ggml_mul_mat(ctx,router,ggml_cast(ctx,g.input,GGML_TYPE_F32));
 ggml_set_type(logits,GGML_TYPE_F32);
 g.probs=ggml_soft_max(ctx,logits);
 g.ids=ggml_argsort_top_k(ctx,g.probs,K);
 auto *rows=ggml_get_rows(ctx,ggml_reshape_3d(ctx,g.probs,1,E,1),g.ids);
 auto *weights2=ggml_reshape_2d(ctx,rows,K,1);
 auto *sum=ggml_sum_rows(ctx,weights2);
 auto *norm=ggml_div(ctx,weights2,ggml_clamp(ctx,sum,6.103515625e-5f,INFINITY));
 g.weights=ggml_reshape_3d(ctx,norm,1,K,1);
 g.gate_w=ggml_new_tensor_3d(ctx,GGML_TYPE_Q6_K,W,F,E);
 g.up_w=ggml_new_tensor_3d(ctx,GGML_TYPE_Q6_K,W,F,E);
 g.down_w=ggml_new_tensor_3d(ctx,GGML_TYPE_Q8_0,F,W,E);
 auto *in=ggml_reshape_3d(ctx,g.input,W,1,1);
 // Mirror only the actual host/non-host type decision, not buffer ownership.
 // No backing, actual model, or router values are constructed here.
 if(host){ggml_set_compute_type(ctx,GGML_TYPE_F32);in=ggml_cast(ctx,in,GGML_TYPE_F32);}
 g.up=ggml_mul_mat_id_ext(ctx,g.up_w,in,g.ids,nullptr,nullptr);
 g.gate=ggml_mul_mat_id_ext(ctx,g.gate_w,in,g.ids,nullptr,nullptr);
 ggml_set_compute_type(ctx,GGML_TYPE_BF16);
 g.act=ggml_swiglu_split(ctx,g.gate,g.up);
 g.down=ggml_mul_mat_id_ext(ctx,g.down_w,g.act,g.ids,nullptr,nullptr);
 if(host)ggml_set_type(g.down,GGML_TYPE_F32);
 g.weighted=ggml_mul(ctx,g.down,g.weights);
 for(int i=0;i<K;++i)g.views[i]=ggml_view_2d(ctx,g.weighted,W,1,g.weighted->nb[2],i*g.weighted->nb[1]);
 g.out=g.views[0];
 for(int i=1;i<K;++i)g.out=ggml_add(ctx,g.out,g.views[i]);
 return g;
}
// A metadata match is deliberately NOT execution admission; transfer and
// lifetime, consumer isolation, actual selected bytes, router values, full
// per-stage CPU oracle, synchronization and transaction remain unproven.
const char* inspect(const Chain& g){
 if(!shape(g.input,W)||g.input->type!=GGML_TYPE_BF16||!canonical(g.input))return "input";
 if(!shape(g.probs,E)||g.probs->type!=GGML_TYPE_F32||!op(g.probs,GGML_OP_SOFT_MAX))return "router";
 if(!shape(g.ids,K)||g.ids->type!=GGML_TYPE_I32||!op(g.ids,GGML_OP_VIEW)||g.ids->view_offs!=0||
   g.ids->nb[0]!=4||g.ids->nb[1]!=E*4||!op(g.ids->src[0],GGML_OP_ARGSORT)||
   g.ids->src[0]->src[0]!=g.probs||g.ids->src[0]->op_params[0]!=GGML_SORT_ORDER_DESC)return "router-ids";
 if(!shape(g.weights,1,K)||g.weights->type!=GGML_TYPE_F32||!canonical(g.weights)||!op(g.weights,GGML_OP_RESHAPE))return "weights";
 const auto *div=g.weights->src[0];
 if(!op(div,GGML_OP_DIV)||!shape(div,K)||div->type!=GGML_TYPE_F32)return "weight-norm";
 const auto *flat=div->src[0],*clamp=div->src[1];
 if(!op(flat,GGML_OP_RESHAPE)||!op(clamp,GGML_OP_CLAMP)||!op(clamp->src[0],GGML_OP_SUM_ROWS)||
    clamp->src[0]->src[0]!=flat)return "weight-norm";
 float lower=0,upper=0;std::memcpy(&lower,clamp->op_params,sizeof(float));std::memcpy(&upper,clamp->op_params+1,sizeof(float));
 if(lower!=6.103515625e-5f||!std::isinf(upper)||upper<0)return "weight-norm-policy";
 const auto *rows=flat->src[0];
 if(!op(rows,GGML_OP_GET_ROWS)||rows->src[1]!=g.ids||!op(rows->src[0],GGML_OP_RESHAPE)||
   rows->src[0]->src[0]!=g.probs)return "weight-router-provenance";
 if(!shape(g.gate_w,W,F,E)||!shape(g.up_w,W,F,E)||!shape(g.down_w,F,W,E)||
    g.gate_w==g.up_w||g.gate_w->type!=GGML_TYPE_Q6_K||g.up_w->type!=GGML_TYPE_Q6_K||g.down_w->type!=GGML_TYPE_Q8_0||
    !canonical(g.gate_w)||!canonical(g.up_w)||!canonical(g.down_w)||g.gate_w->view_src||g.up_w->view_src||g.down_w->view_src)return "weight-bank";
 if(!op(g.gate,GGML_OP_MUL_MAT_ID)||!op(g.up,GGML_OP_MUL_MAT_ID)||!op(g.down,GGML_OP_MUL_MAT_ID)||
    !no_extra(g.gate,3)||!no_extra(g.up,3)||!no_extra(g.down,3)||
    g.gate->src[0]!=g.gate_w||g.up->src[0]!=g.up_w||g.down->src[0]!=g.down_w||
    g.gate->src[2]!=g.ids||g.up->src[2]!=g.ids||g.down->src[2]!=g.ids||
    g.gate->src[1]!=g.up->src[1]||g.down->src[1]!=g.act)return "selected-projection-provenance";
 auto *in=g.gate->src[1];
 if(!shape(in,W)||!shape(g.gate,F,K)||!shape(g.up,F,K)||!shape(g.act,F,K)||!shape(g.down,W,K)||
    !shape(g.weighted,W,K)||!shape(g.out,W))return "projection-shape";
 if(g.gate->type!=GGML_TYPE_BF16||g.up->type!=GGML_TYPE_BF16||g.act->type!=GGML_TYPE_BF16||
    g.down->type!=GGML_TYPE_BF16||g.weighted->type!=GGML_TYPE_BF16||g.out->type!=GGML_TYPE_BF16)return "unsupported-stage-type";
 if(!op(in,GGML_OP_RESHAPE)||in->src[0]!=g.input||in->type!=GGML_TYPE_BF16||!canonical(in)||
    !canonical(g.gate)||!canonical(g.up)||!canonical(g.act)||!canonical(g.down)||!canonical(g.weighted)||!canonical(g.out))return "projection-stride";
 if(!op(g.act,GGML_OP_GLU)||ggml_get_glu_op(g.act)!=GGML_GLU_OP_SWIGLU||g.act->op_params[1]!=0||
    g.act->src[0]!=g.gate||g.act->src[1]!=g.up||!no_extra(g.act,2))return "activation";
 if(!op(g.weighted,GGML_OP_MUL)||g.weighted->src[0]!=g.down||g.weighted->src[1]!=g.weights||!no_extra(g.weighted,2))return "weighted";
 for(int i=0;i<K;++i){
   auto *v=g.views[i];
   if(!shape(v,W)||v->type!=GGML_TYPE_BF16||!op(v,GGML_OP_VIEW)||v->src[0]!=g.weighted||v->view_src!=g.weighted||
      v->view_offs!=size_t(i)*g.weighted->nb[1]||v->nb[0]!=g.weighted->nb[0]||v->nb[1]!=g.weighted->nb[2])return "ordered-view";
 }
 auto *cursor=g.out;
 for(int i=K-1;i>=1;--i){
  if(!op(cursor,GGML_OP_ADD)||cursor->type!=GGML_TYPE_BF16||!shape(cursor,W)||!canonical(cursor)||
    cursor->src[1]!=g.views[i]||!no_extra(cursor,2))return "ordered-add";
  cursor=cursor->src[0];
 }
 if(cursor!=g.views[0])return "ordered-add";
 return "metadata-match-only";
}
int main(){
 auto *ctx=ggml_init({2u*1024u*1024u,nullptr,true});
 if(!ctx)return 2;
 auto bf=make(ctx,false),host=make(ctx,true);
 unsigned seen=0,fail=0;
 auto test=[&](const char* name,bool good){++seen;if(!good)++fail;std::printf("%s %s\n",good?"PASS":"FAIL",name);};
 auto reason=[](const Chain& g,const char* expected){auto r=inspect(g);std::printf("  decision=%s\n",r);return !std::strcmp(r,expected);};
 auto *graph=ggml_new_graph_custom(ctx,256,false);ggml_build_forward_expand(graph,bf.out);
 std::printf("metadata nodes=%d pool=%zu topk-strides=%zu/%zu weighted-view-stride=%zu BF16 stages=%s/%s/%s/%s/%s/%s HOST=%s/%s/%s/%s/%s/%s\n",
  ggml_graph_n_nodes(graph),ggml_used_mem(ctx),bf.ids->nb[0],bf.ids->nb[1],bf.views[1]->nb[1],
  ggml_type_name(bf.gate->type),ggml_type_name(bf.up->type),ggml_type_name(bf.act->type),ggml_type_name(bf.down->type),ggml_type_name(bf.weighted->type),ggml_type_name(bf.out->type),
  ggml_type_name(host.gate->type),ggml_type_name(host.up->type),ggml_type_name(host.act->type),ggml_type_name(host.down->type),ggml_type_name(host.weighted->type),ggml_type_name(host.out->type));
 test("no tensor data or native model/backend",!bf.gate_w->data&&!bf.up_w->data&&!bf.down_w->data&&!bf.out->data&&!host.out->data);
 test("exact constructed BF16 chain metadata only",reason(bf,"metadata-match-only"));
 test("host F32 dots retain F32 GLU despite restored BF16 compute context",host.gate->type==GGML_TYPE_F32&&host.act->type==GGML_TYPE_F32&&host.out->type==GGML_TYPE_F32&&reason(host,"unsupported-stage-type"));
 auto swap_id=bf.up->src[2];bf.up->src[2]=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,K);
 test("equal-shaped different router IDs refused",reason(bf,"selected-projection-provenance"));bf.up->src[2]=swap_id;
 auto stride=bf.gate_w->nb[2];bf.gate_w->nb[2]+=1;
 test("malformed bank expert stride refused",reason(bf,"weight-bank"));bf.gate_w->nb[2]=stride;
 auto shape0=bf.up->ne[1];bf.up->ne[1]=K-1;
 test("wrong route count refused",reason(bf,"projection-shape"));bf.up->ne[1]=shape0;
 auto id_stride=bf.ids->nb[1];bf.ids->nb[1]=K*4;
 test("mistaken dense top-k stride refused",reason(bf,"router-ids"));bf.ids->nb[1]=id_stride;
 std::swap(bf.act->src[0],bf.act->src[1]);
 test("gate/up reversal refused",reason(bf,"activation"));std::swap(bf.act->src[0],bf.act->src[1]);
 auto weight_src=bf.weighted->src[1];bf.weighted->src[1]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,1,K);
 test("same-shape unrelated router weight refused",reason(bf,"weighted"));bf.weighted->src[1]=weight_src;
 auto *raw=bf.weights->src[0]->src[0]->src[0];auto *rawid=raw->src[1];raw->src[1]=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,K);
 test("weights from wrong route provenance refused",reason(bf,"weight-router-provenance"));raw->src[1]=rawid;
 auto *last=bf.out->src[1];bf.out->src[1]=bf.views[6];
 test("reordered/duplicated addition refused",reason(bf,"ordered-add"));bf.out->src[1]=last;
 auto offset=bf.views[3]->view_offs;bf.views[3]->view_offs+=bf.weighted->nb[1];
 test("wrong weighted view offset refused",reason(bf,"ordered-view"));bf.views[3]->view_offs=offset;
 auto *out=bf.out;auto *shared=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,W,1);bf.out=ggml_add(ctx,out,shared);
 test("shared expert addition is outside routed fusion",reason(bf,"ordered-add"));bf.out=out;
 auto *scale=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);bf.down->src[3]=scale;
 test("unhandled extra weight scale refused",reason(bf,"selected-projection-provenance"));bf.down->src[3]=nullptr;
 test("restored original metadata can be matched again; still no execution admission",reason(bf,"metadata-match-only"));
 std::printf("RESULT %u/%u (metadata only; CPU authoritative default)\n",seen-fail,seen);
 ggml_free(ctx);return fail?1:0;
}
