#include "kernel_common.hpp"
#include "fwd_kernel.cpp"

namespace {
// Specialize the shared loop for complete FP32 vector widths. Both
// layouts share this instantiation since packed full sequences have BSND
// physical strides. The host supplies the different LSE strides.
template <typename T, uint32_t Width, fa950_plan::UniformMode Mode>
inline void LaunchUniform(const UniformLaunchArgs& a)
{
    FAInfer<T, float, Format::BSND, Format::BSND, CacheMode::normalCache, PageShape::normalShape, MaskCategory::NO_MASK,
            CacheLayout::nd, true, false, Width, Mode, UniformFwd>
        <<<a.cores, nullptr, a.stream>>>(a.q, a.k, a.v, nullptr, nullptr, a.out, a.lse, nullptr, nullptr, nullptr,
                                         nullptr, a.workspace, nullptr, nullptr, a.uniform.sk, a.uniform);
}

template <typename T, uint32_t Width = FLOAT_VECTOR_SIZE>
inline void DispatchUniform(const UniformLaunchArgs& a)
{
    using Mode = fa950_plan::UniformMode;
    const auto& p = a.uniform;
    if constexpr (Width < 256U) {
        if (p.width != Width) {
            return DispatchUniform<T, Width + FLOAT_VECTOR_SIZE>(a);
        }
    } else if constexpr (Width == 256U) {
        if (p.width != Width) {
            return DispatchUniform<T, 512U>(a);
        }
    }
    if (p.splits > 1U) {
        return LaunchUniform<T, Width, Mode::SplitDecode>(a);
    }
    if (p.sq == 1U) {
        return LaunchUniform<T, Width, Mode::Decode>(a);
    }
    if ((p.sq | p.sk) % fa950_task::KV_TILE != 0U) {
        return LaunchUniform<T, Width, Mode::Prefill>(a);
    }
    constexpr auto plan = fa950_plan::PlanUniform(Width);
    if constexpr (plan.residentSlots >= 2U && !plan.pieces) {
        if (p.sk / fa950_task::KV_TILE <= plan.residentSlots) {
            return LaunchUniform<T, Width, Mode::ResidentPrefill>(a);
        }
    }
    return LaunchUniform<T, Width, Mode::FullPrefill>(a);
}

} // namespace

void LaunchUniform950(const UniformLaunchArgs& args)
{
    DispatchUniform<bfloat16_t>(args);
}
