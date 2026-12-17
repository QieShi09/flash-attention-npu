#pragma once

#include <cstdint>
#include <type_traits>
#include "acl/acl.h"

struct UniformFwd {
    uint32_t batches, sq, sk, hq, hk, group, lseHeadStride, splits, width;
    float scale;
};
static_assert(sizeof(UniformFwd) == 40 && std::is_trivially_copyable_v<UniformFwd>);

struct UniformLaunchArgs {
    UniformFwd uniform;
    aclrtStream stream;
    uint8_t *q, *k, *v, *out, *lse, *workspace;
    uint32_t cores;
};

void LaunchUniform950(const UniformLaunchArgs& args);
