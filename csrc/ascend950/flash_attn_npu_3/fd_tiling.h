// Copyright (c) 2026, Minghua Shen.
#pragma once
#include "tilingdata.h"
#include "fused_task.h"
#include "../fd_schedule.h"

namespace fa950_fd {
template <class QueryLength, class KvLength>
inline void Build(FAInferTilingData& tiling, uint32_t cores, uint32_t splits, QueryLength queryLength,
                  KvLength kvLength)
{
    tiling.flashDecodeFlag = 0U;
    if (splits == 1U || tiling.batch > MAX_FD_BASE_TASKS || tiling.maxKvSeqlen < 1024U || tiling.maxQSeqlen > 16U ||
        tiling.kvHeads == 0U || tiling.maxQSeqlen * (tiling.numHeads / tiling.kvHeads) > 128U) {
        return;
    }

    FdBaseTask bases[MAX_FD_BASE_TASKS]{};
    uint32_t count = 0U;
    for (uint32_t batch = 0; batch < tiling.batch; ++batch) {
        const uint32_t q = queryLength(batch);
        const uint32_t kv = kvLength(batch);
        if (q == 0U || kv == 0U) {
            return;
        }
        const auto shape =
            fa950_task::FdShape(q, tiling.numHeads, tiling.kvHeads, tiling.qBaseTile, tiling.quantMode != 0U);
        if (shape.totalTasks > MAX_FD_BASE_TASKS - count) {
            return;
        }
        const uint32_t tiles = fa950_task::CeilDiv(kv, tiling.kvBaseTile);
        for (uint32_t i = 0; i < shape.totalTasks; ++i) {
            const auto task = fa950_task::Decode(shape, i, q, tiling.numHeads, tiling.kvHeads, tiling.qBaseTile,
                                                 tiling.taskOrderMode);
            bases[count++] = {tiles, task.qRows * task.heads, batch, task.qStart, task.qRows, task.headStart};
        }
    }
    ResetFdSchedules(&tiling);
    tiling.fdPartialCapacity = MAX_FD_PARTIAL_NUM;
    Schedule(&tiling, bases, count, cores, splits);
}
} // namespace fa950_fd
