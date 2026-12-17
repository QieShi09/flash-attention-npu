#pragma once

#include "uniform_fwd.h"
#include "../profiling/fa_profiled_command.hpp"
#include <algorithm>
#include <cmath>

namespace fa950_uniform {
// Packed lengths are bounded by their declared maxima. Equality of both
// totals proves that all sequences are full without reading device prefixes.
inline bool PackedFull(int64_t batch, int64_t sq, int64_t sk, int64_t totalQ, int64_t totalK)
{
    return sq > 0 && sk > 0 && sq <= INT32_MAX && sk <= INT32_MAX && totalQ <= INT32_MAX && totalK <= INT32_MAX &&
           batch * sq == totalQ && batch * sk == totalK;
}

inline bool Supported(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, int64_t batch, int64_t sq,
                      int64_t sk, int64_t hq, int64_t hk)
{
    const int64_t width = q.size(-1);
    return q.scalar_type() == at::kBFloat16 && width == v.size(-1) && width % 64 == 0 && (sq > 1 || hq / hk <= 128) &&
           k.sizes() == v.sizes() && q.dim() == k.dim() && sk > 0 && sk <= INT32_MAX && hq <= UINT32_MAX / width &&
           q.numel() / width <= UINT32_MAX &&
           uint64_t(batch) * hq * ((sq + 127ULL) / 128) <= (UINT32_MAX - 2ULL) / ((sk + 127ULL) / 128);
}

inline uint32_t SelectSplits(const UniformFwd& p, uint32_t cores)
{
    if (p.sq != 1U) {
        return 1U;
    }
    constexpr uint32_t minTiles = 4U;
    const uint32_t tiles = p.sk / 128U;
    const uint32_t budget = tiles < minTiles * (cores / 2) ? cores / 2 : cores;
    const uint32_t spare = std::min(budget, MAX_FD_ACTIVE_CORE_NUM) / (p.batches * p.hk);
    // One complete FP32 row across all splits must fit in the combine UB.
    const uint32_t rowBudget = FD_COMBINE_O_INPUT_ELEMS / p.width;
    return std::max(1U, std::min({spare, tiles / minTiles, rowBudget}));
}

inline void Run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& out, at::Tensor& lse,
                uint32_t batches, uint32_t sq, uint32_t sk, uint32_t hq, uint32_t hk, float scale, bool autoSplit,
                uint32_t cores, aclrtStream stream, fa_profile::TensorInfo profile)
{
    UniformFwd p{batches, sq, sk, hq, hk, hq / hk, uint32_t(q.dim() == 3 ? q.size(0) : sq), 1U, uint32_t(q.size(-1)),
                 scale};
    at::Tensor partials;
    if (sq == 1U) {
        p.splits = autoSplit ? SelectSplits(p, cores) : 1U;
        cores = std::min(cores, batches * hk * p.splits);
        if (p.splits > 1U) {
            const int64_t floats = int64_t(cores) * (128U + p.group * p.width);
            partials = at::empty({floats}, q.options().dtype(at::kFloat));
        }
    }
    auto ptr = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    UniformLaunchArgs args{
        p, stream, ptr(q), ptr(k), ptr(v), ptr(out), ptr(lse), partials.defined() ? ptr(partials) : nullptr, cores};
    fa_profile::RunAiCore("ascendc_fa_infer", stream, cores, std::move(profile), [args] { LaunchUniform950(args); });
}
} // namespace fa950_uniform
