/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#pragma once
#include "fd_split_policy.h"

namespace fa950_fd {
constexpr uint32_t MAX_FD_COMBINE_TASKS = 32;
constexpr uint32_t MAX_FD_BASE_TASKS = 32;
constexpr uint32_t MAX_FD_CANDIDATES = 1024;
constexpr uint64_t FD_WORKSPACE_ALIGNMENT = 512;
struct FdBaseTask {
    uint32_t kvTiles;
    uint32_t rowNum;
    uint32_t batchIdx;
    uint32_t qStart;
    uint32_t qRows;
    uint32_t qHeadStart;
};

struct FdCandidate {
    uint32_t baseTask;
    uint32_t kvBegin;
    uint32_t kvEnd;
    uint64_t cost;
};

inline uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return alignment == 0 ? value : ((value + alignment - 1) / alignment) * alignment;
}

template <class Tiling>
inline bool FillFdCombineCoreSchedules(Tiling& tiling)
{
    struct SourcePartition {
        uint32_t task;
        uint32_t subBlock;
        uint32_t rows;
    };
    SourcePartition partitions[MAX_FD_COMBINE_AIV_NUM]{};
    uint32_t partitionCount = 0;
    uint64_t totalLoad = 0U;
    for (uint32_t task = 0U; task < tiling.fdCombineTaskNum; ++task) {
        const uint32_t rows = tiling.fdCombineTaskInfo[task].rowNum;
        const uint32_t sourceSplit = std::min(
            rows, static_cast<uint32_t>(AlignUp(rows, tiling.quantMode == 1 ? 32U : 8U)) / FD_SOURCE_SUB_BLOCK_NUM);
        const uint32_t sourceRows[FD_SOURCE_SUB_BLOCK_NUM] = {sourceSplit, rows - sourceSplit};
        for (uint32_t sub = 0U; sub < FD_SOURCE_SUB_BLOCK_NUM; ++sub) {
            if (sourceRows[sub] != 0U) {
                partitions[partitionCount++] = {task, sub, sourceRows[sub]};
            }
        }
        totalLoad += static_cast<uint64_t>(rows) * tiling.fdCombineSchedules[task].partialCount;
    }

    const uint32_t aivNum = tiling.fdActiveCoreNum * FD_SOURCE_SUB_BLOCK_NUM;
    // FD has fewer base tasks than active AICs, hence every nonempty
    // source partition can reserve at least one AIV.
    if (aivNum == 0U || partitionCount > aivNum) {
        return false;
    }
    const uint64_t averageLoad = std::max<uint64_t>(1U, (totalLoad + aivNum - 1U) / aivNum);
    uint32_t extraAivs = aivNum - static_cast<uint32_t>(partitionCount);
    uint32_t nextAiv = 0U;
    for (uint32_t p = 0; p < partitionCount; ++p) {
        const auto& partition = partitions[p];
        const uint64_t load =
            static_cast<uint64_t>(partition.rows) * tiling.fdCombineSchedules[partition.task].partialCount;
        // Reserve one AIV for every remaining partition before deriving
        // the row extent. Recompute the actual count after ceil rounding.
        const uint32_t initialAivs = static_cast<uint32_t>(
            std::min<uint64_t>(std::max<uint64_t>(1U, load / averageLoad), std::min(partition.rows, extraAivs + 1U)));
        const uint32_t rowsPerAiv = (partition.rows + initialAivs - 1U) / initialAivs;
        const uint32_t usedAivs = (partition.rows + rowsPerAiv - 1U) / rowsPerAiv;
        for (uint32_t i = 0U; i < usedAivs; ++i) {
            const uint32_t row = i * rowsPerAiv;
            tiling.fdCombineCoreSchedules[nextAiv++] = {partition.task, partition.subBlock, row,
                                                        std::min(rowsPerAiv, partition.rows - row)};
        }
        extraAivs -= usedAivs - 1U;
    }
    tiling.fdCombineAivNum = nextAiv;

    // One combine task has no inter-task imbalance to remove. For the
    // no-LSE path, also retain uniform dispatch when its busiest AIV's
    // aggregate partial O fits the existing input buffer: extra metadata
    // and per-AIV rounds can cost more than the small reduction in work.
    // Derive this from actual partials/rows, never the requested splits.
    tiling.fdCombineUseUniform = 0U;
    if (tiling.fdCombineTaskNum == 1U) {
        tiling.fdCombineUseUniform = FD_COMBINE_UNIFORM_NO_LSE | FD_COMBINE_UNIFORM_WITH_LSE;
    } else {
        const uint32_t rowTile =
            std::min(FD_COMBINE_ROW_TILE, std::max(1U, (tiling.fdCombineRowNum + aivNum - 1U) / aivNum));
        uint64_t uniformLoads[MAX_FD_COMBINE_AIV_NUM]{};
        uint32_t uniformRounds[MAX_FD_COMBINE_AIV_NUM]{};
        uint32_t tile = 0U;
        for (uint32_t p = 0; p < partitionCount; ++p) {
            const auto& partition = partitions[p];
            for (uint32_t row = 0U; row < partition.rows; row += rowTile) {
                const uint32_t core = tile++ % aivNum;
                ++uniformRounds[core];
                uniformLoads[core] += static_cast<uint64_t>(std::min(rowTile, partition.rows - row)) *
                                      tiling.fdCombineSchedules[partition.task].partialCount;
            }
        }
        const uint64_t maxInputElems =
            *std::max_element(uniformLoads, uniformLoads + aivNum) * AlignUp(tiling.embeddingSizeV, 8U);
        if (maxInputElems <= FD_COMBINE_O_INPUT_ELEMS) {
            tiling.fdCombineUseUniform = FD_COMBINE_UNIFORM_NO_LSE;
            uint32_t balancedRounds = 0U;
            for (uint32_t core = 0U; core < tiling.fdCombineAivNum; ++core) {
                balancedRounds =
                    std::max(balancedRounds, (tiling.fdCombineCoreSchedules[core].rowCount + FD_COMBINE_ROW_TILE - 1U) /
                                                 FD_COMBINE_ROW_TILE);
            }
            // With no multi-buffer input to remove, adding a whole extra
            // row round can also outweigh balancing the LSE stores.
            if (balancedRounds > *std::max_element(uniformRounds, uniformRounds + aivNum)) {
                tiling.fdCombineUseUniform |= FD_COMBINE_UNIFORM_WITH_LSE;
            }
        }
    }
    return true;
}

// Clear both schedule tables. Called before either schedule is built so a tail
// attempt that gives up cannot leave stale entries behind for the legacy path.
template <class Tiling>
inline void ResetFdSchedules(Tiling* tilingData)
{
    tilingData->fdCombineTaskNum = 0U;
    tilingData->fdCombineRowNum = 0U;
    tilingData->fdCombineAivNum = 0U;
    tilingData->fdCombineUseUniform = 0U;
    for (auto& schedule : tilingData->fdCombineCoreSchedules) {
        schedule = {};
    }
    for (uint32_t i = 0U; i < MAX_FD_ACTIVE_CORE_NUM; ++i) {
        // Empty schedules keep inactive cores out of the task loop without
        // unsigned -1 casts.
        tilingData->fdDecodeSchedules[i] = {0, 0, 0, 0};
    }
    for (uint32_t i = 0U; i < MAX_FD_COMBINE_TASKS; ++i) {
        tilingData->fdCombineSchedules[i] = {-1, -1, -1, 0};
        tilingData->fdCombineTaskInfo[i] = {};
    }
}

// Shared tail of both FD schedules: reserve the partial regions and hand the
// on-chip QK/softmax/PV/rescale buffers to the partial pass.
template <class Tiling>
inline void FinalizeFdWorkspace(Tiling* tilingData, uint32_t maxFdRows, uint32_t embeddingSizeV)
{
    tilingData->fdRowCapacity = static_cast<uint32_t>(AlignUp(maxFdRows, 8));
    tilingData->fdLseSubStride = tilingData->quantMode == 1
                                     ? static_cast<uint32_t>(AlignUp(tilingData->fdRowCapacity, 32U) / 2U)
                                     : static_cast<uint32_t>(AlignUp((tilingData->fdRowCapacity + 1U) / 2U, 8U));
    // The FD pipeline keeps QK/softmax/PV/rescale buffers on chip.
    tilingData->qkOutSize = 0;
    tilingData->smOnlineOutSize = 0;
    tilingData->pvOutSize = 0;
    tilingData->UpdateSize = 0;
    tilingData->fdPartialLseOffset = 0;
    const uint64_t partialLseSize =
        static_cast<uint64_t>(tilingData->fdPartialCapacity) * 2 * tilingData->fdLseSubStride * sizeof(float);
    tilingData->fdPartialOOffset = AlignUp(tilingData->fdPartialLseOffset + partialLseSize, FD_WORKSPACE_ALIGNMENT);
    const uint64_t partialOSize = static_cast<uint64_t>(tilingData->fdPartialCapacity) * tilingData->fdRowCapacity *
                                  embeddingSizeV * sizeof(float);
    tilingData->fdWorkspaceEnd = tilingData->fdPartialOOffset + partialOSize;
    tilingData->workSpaceSize = tilingData->fdWorkspaceEnd;
    tilingData->flashDecodeFlag = 1;
}

template <class Tiling>
inline bool Schedule(Tiling* tilingData, const FdBaseTask* bases, uint32_t baseTaskCount, uint32_t coreCount,
                     uint32_t numSplits)
{
    const uint32_t activeCoreCapacity = std::min(coreCount, MAX_FD_ACTIVE_CORE_NUM);
    const uint32_t combineCapacity = MAX_FD_COMBINE_TASKS;
    tilingData->fdBaseTaskNum = baseTaskCount;
    if (baseTaskCount == 0 || baseTaskCount > combineCapacity || activeCoreCapacity < 2) {
        return false;
    }

    uint32_t splitCounts[MAX_FD_BASE_TASKS]{};
    uint32_t totalSegments = baseTaskCount;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        splitCounts[base] = 1;
    }
    if (numSplits > 1) {
        totalSegments = 0;
        for (uint32_t base = 0; base < baseTaskCount; ++base) {
            splitCounts[base] = numSplits < bases[base].kvTiles ? numSplits : bases[base].kvTiles;
            totalSegments += splitCounts[base];
        }
    } else {
        // Same wave/cost model as host tiling (fwd_tiling_policy.h). Splitting
        // only "until the cores are filled" is not enough: when the base tasks
        // already outnumber the cores, the last wave is partial and one extra
        // KV split balances it, which is exactly what host tiling picks.
        uint32_t repKvTiles = 0;
        uint32_t repRowNum = 0;
        bool singleRowDecode = true;
        for (uint32_t base = 0; base < baseTaskCount; ++base) {
            repKvTiles = repKvTiles > bases[base].kvTiles ? repKvTiles : bases[base].kvTiles;
            repRowNum = repRowNum > bases[base].rowNum ? repRowNum : bases[base].rowNum;
            singleRowDecode = singleRowDecode && bases[base].qRows == 1U;
        }
        const uint32_t fdSplitCap = MAX_FD_PARTIAL_NUM / baseTaskCount;
        const uint32_t fdSplit = fa950_plan::FdAutoSplit(baseTaskCount, activeCoreCapacity, repKvTiles, repRowNum,
                                                         singleRowDecode, fdSplitCap);
        if (fdSplit < 2U) {
            return false;
        }
        totalSegments = 0;
        for (uint32_t base = 0; base < baseTaskCount; ++base) {
            splitCounts[base] = fdSplit < bases[base].kvTiles ? fdSplit : bases[base].kvTiles;
            totalSegments += splitCounts[base];
        }
        if (totalSegments > tilingData->fdPartialCapacity) {
            return false;
        }
    }

    FdCandidate candidates[MAX_FD_CANDIDATES]{};
    uint32_t candidateCount = 0;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        for (uint32_t split = 0; split < splitCounts[base]; ++split) {
            if (candidateCount >= MAX_FD_CANDIDATES) {
                return false;
            }
            const uint32_t begin =
                static_cast<uint32_t>(static_cast<uint64_t>(bases[base].kvTiles) * split / splitCounts[base]);
            const uint32_t end =
                static_cast<uint32_t>(static_cast<uint64_t>(bases[base].kvTiles) * (split + 1) / splitCounts[base]);
            candidates[candidateCount++] = {base, begin, end,
                                            static_cast<uint64_t>(bases[base].rowNum) * (end - begin)};
        }
    }

    const uint32_t activeCores = activeCoreCapacity < candidateCount ? activeCoreCapacity : candidateCount;
    // Host parity: the veto is "splitting produced no extra segments", not
    // "there are more base tasks than cores" (that case still balances waves).
    if (activeCores < 2U || candidateCount <= baseTaskCount) {
        return false;
    }

    uint64_t totalCost = 0;
    for (uint32_t i = 0; i < candidateCount; ++i) {
        totalCost += candidates[i].cost;
    }
    uint32_t coreBegin[MAX_FD_ACTIVE_CORE_NUM]{};
    uint32_t candidateBegin = 0;
    uint64_t consumedCost = 0;
    for (uint32_t core = 0; core < activeCores; ++core) {
        coreBegin[core] = candidateBegin;
        const uint32_t coresLeft = activeCores - core;
        const uint32_t maxEnd = candidateCount - (coresLeft - 1);
        uint32_t end = candidateBegin + 1;
        const uint64_t target = totalCost * (core + 1) / activeCores;
        while (end < maxEnd && consumedCost + candidates[end - 1].cost < target) {
            consumedCost += candidates[end - 1].cost;
            ++end;
        }
        consumedCost += candidates[end - 1].cost;
        candidateBegin = end;
        const FdCandidate& first = candidates[coreBegin[core]];
        const FdCandidate& last = candidates[end - 1];
        tilingData->fdDecodeSchedules[core] = {static_cast<int32_t>(first.baseTask),
                                               static_cast<int32_t>(last.baseTask + 1),
                                               static_cast<int32_t>(first.kvBegin), static_cast<int32_t>(last.kvEnd)};
    }

    uint32_t partialStart = 0;
    uint32_t combineCount = 0;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        int32_t firstCore = -1;
        uint32_t partialCount = 0;
        for (uint32_t core = 0; core < activeCores; ++core) {
            const FdDecodeSchedule& schedule = tilingData->fdDecodeSchedules[core];
            if (schedule.baseTaskStart <= static_cast<int32_t>(base) &&
                static_cast<int32_t>(base) < schedule.baseTaskEnd) {
                if (firstCore < 0) {
                    firstCore = static_cast<int32_t>(core);
                }
                ++partialCount;
            }
        }
        if (partialCount > 1) {
            if (combineCount >= MAX_FD_COMBINE_TASKS) {
                return false;
            }
            tilingData->fdCombineSchedules[combineCount] = {static_cast<int32_t>(base), firstCore,
                                                            static_cast<int32_t>(partialStart),
                                                            static_cast<int32_t>(partialCount)};
            const auto& info = bases[base];
            tilingData->fdCombineTaskInfo[combineCount++] = {info.batchIdx, info.qStart, info.qRows, info.qHeadStart,
                                                             info.rowNum};
            tilingData->fdCombineRowNum += info.rowNum;
            partialStart += partialCount;
        }
    }

    if (combineCount == 0 || partialStart > tilingData->fdPartialCapacity) {
        return false;
    }
    tilingData->fdActiveCoreNum = activeCores;
    tilingData->fdCombineTaskNum = combineCount;
    tilingData->fdPartialTaskNum = partialStart;
    if (!FillFdCombineCoreSchedules(*tilingData)) {
        return false;
    }

    uint32_t maxFdRows = 0;
    for (uint32_t base = 0; base < baseTaskCount; ++base) {
        maxFdRows = maxFdRows > bases[base].rowNum ? maxFdRows : bases[base].rowNum;
    }
    FinalizeFdWorkspace(tilingData, maxFdRows, tilingData->embeddingSizeV);
    return true;
}
} // namespace fa950_fd
