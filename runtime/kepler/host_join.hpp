// Host-side output ordering bridge for explicitly CPU/GPU-computed routes.
// Does not choose routes, normalize gates, move data or infer residency.
#pragma once
#include "packed.hpp"
#include <vector>
namespace layerlab::kepler {
struct RouteView {
    size_t position, rows;
    const float* values;
    const Status* statuses;
};
inline Status join_routes(size_t rows,size_t routes,const float* route_weights,
                          size_t weight_count,const RouteView* pieces,size_t piece_count,
                          const float* shared,size_t shared_count,
                          float* output,size_t output_count) {
    if (!rows || !routes || !route_weights || !pieces || !output ||
        weight_count!=routes || piece_count!=routes || output_count!=rows ||
        rows>SIZE_MAX/sizeof(float) || routes>SIZE_MAX/sizeof(RouteView*) ||
        ((shared==nullptr) != (shared_count==0)) ||
        (shared && shared_count!=rows)) return Status::bad_shape;
    std::vector<const RouteView*> ordered(routes,nullptr);
    for(size_t i=0;i<routes;++i) {
        const auto& p=pieces[i];
        if(p.position>=routes || p.rows!=rows || !p.values || !p.statuses ||
           ordered[p.position]) return Status::bad_shape;
        ordered[p.position]=&p;
    }
    std::vector<float> result(rows,0);
    if(shared) for(size_t j=0;j<rows;++j) {
        if(!finite(shared[j])) return Status::nonfinite;
        result[j]=shared[j];
    }
    for(size_t i=0;i<routes;++i) {
        const auto& p=*ordered[i];
        if(!finite(route_weights[i])) return Status::nonfinite;
        for(size_t j=0;j<rows;++j) {
            if(p.statuses[j]!=Status::ok) return p.statuses[j];
            if(!finite(p.values[j])) return Status::nonfinite;
            const float term=route_weights[i]*p.values[j];
            if(!finite(term)) return Status::nonfinite;
            result[j]+=term;
            if(!finite(result[j])) return Status::nonfinite;
        }
    }
    // Commit only after all route positions and numeric results pass.
    for(size_t j=0;j<rows;++j) output[j]=result[j];
    return Status::ok;
}
}
