// Copyright (c) 2026, Minghua Shen.

#ifndef FWD_DISPATCH_HPP
#define FWD_DISPATCH_HPP

#include <cstdint>
#include <cstddef>
#include <type_traits>
#include "acl/acl.h"
#include "kernel_common.hpp" // Format / CacheMode / PageShape / MaskCategory / CacheLayout

struct FwdLaunchArgs {
    bool is_bf16;
    Format layout; // TND, BSND or BNSD
    MaskCategory mask_category;
    bool paged_kv;
    bool enable_dn;   // use the FAInferDn fast path
    bool lse_mode;    // return softmax LSE
    bool has_softcap; // softcap > 0: selects the softcap kernel instance
    uint32_t block_dim;
    aclrtStream stream;
    uint8_t* q_device;
    uint8_t* k_device;
    uint8_t* v_device;
    uint8_t* mask_device;        // may be nullptr when not masked
    uint8_t* block_table_device; // may be nullptr when !paged_kv
    uint8_t* o_device;
    uint8_t* lse_device;
    uint8_t* q_seq_device;
    uint8_t* kv_seq_device;
    uint8_t* seq_used_q_device;  // per-batch used Q lengths (seqused_q); nullptr when absent
    uint8_t* seq_used_kv_device; // per-batch used KV lengths (seqused_k); nullptr when absent
    uint8_t* workspace_device;
    uint8_t* tiling_device;
    float scale_value;
    float softcap_value;
    uint32_t num_blocks;
    uint32_t max_num_blocks_per_batch;
    int64_t kv_seqlen_allocated; // allocated KV sequence length (BNSD S, dense BSND S)
    uint32_t quant_mode = 0;
    uint8_t* q_descale_device = nullptr;
    uint8_t* k_descale_device = nullptr;
    uint8_t* v_descale_device = nullptr;
    FwdStorageParams storage;
    // Vector pass width for rescale O, selected from Dv on the host.
    uint32_t col_blocks = 64U;
};

// Cross-frontend ABI guard: the host TU builds FwdLaunchArgs and ASC TUs
// consume it; both toolchains compile this header (-std=c++17 on the ASC
// side, C++17/C++20 on the host side), so these pinned offsets turn any
// header-region layout divergence into a compile error instead of a silent
// cross-frontend mismatch.
static_assert(std::is_trivially_copyable<FwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(std::is_standard_layout<FwdLaunchArgs>::value, "cross-frontend launch ABI");
static_assert(offsetof(FwdLaunchArgs, stream) == 24, "cross-frontend launch ABI");

// Keep each (dtype, layout, rescale width) specialization in exactly one
// generated translation unit. The host frontend does not expose ASC dtypes.
template <typename DType, Format kLayout, uint32_t ColBlocks>
void launch_fwd_width(const FwdLaunchArgs& a);

#if defined(__CCE__)
#define FA950_EXTERN_WIDTHS(DTYPE, LAYOUT) \
    extern template void launch_fwd_width<DTYPE, LAYOUT, 64U>(const FwdLaunchArgs&); \
    extern template void launch_fwd_width<DTYPE, LAYOUT, 128U>(const FwdLaunchArgs&); \
    extern template void launch_fwd_width<DTYPE, LAYOUT, 192U>(const FwdLaunchArgs&); \
    extern template void launch_fwd_width<DTYPE, LAYOUT, 256U>(const FwdLaunchArgs&)
FA950_EXTERN_WIDTHS(float8_e4m3_t, Format::TND);
FA950_EXTERN_WIDTHS(float8_e4m3_t, Format::BSND);
FA950_EXTERN_WIDTHS(float8_e4m3_t, Format::BNSD);
FA950_EXTERN_WIDTHS(bfloat16_t, Format::TND);
FA950_EXTERN_WIDTHS(bfloat16_t, Format::BSND);
FA950_EXTERN_WIDTHS(bfloat16_t, Format::BNSD);
FA950_EXTERN_WIDTHS(half, Format::TND);
FA950_EXTERN_WIDTHS(half, Format::BSND);
FA950_EXTERN_WIDTHS(half, Format::BNSD);
#undef FA950_EXTERN_WIDTHS
#endif

// Dtype/quant-agnostic entry, defined in fwd_dispatch_impl.hpp. Host TUs call
// this so they never name the ASC dtype types (unavailable to the host frontend
// that compiles flash_api.cpp / mha_fwd.cpp for torch >= 2.14).
void launch_fwd_dispatch(const FwdLaunchArgs& a);

inline void launch_fwd(const FwdLaunchArgs& a)
{
    launch_fwd_dispatch(a);
}

#endif // FWD_DISPATCH_HPP
