// Copyright (c) 2026, Minghua Shen.
#pragma once
#include <algorithm>
#include <cstdint>

namespace fa950_plan {
constexpr uint32_t FD_COMBINE_TAX_PERCENT = 15U;
constexpr uint32_t FD_MIN_GAIN_PERCENT = 10U;
constexpr uint32_t FD_MAX_AUTO_KV_TILES = 128U;
constexpr uint32_t FD_PARTIAL_BUDGET = 4096U;
constexpr uint32_t FD_MIN_AUTO_KV_TILES = 16U;
constexpr uint32_t FD_SINGLE_WAVE_KV_TILES = 32U;
constexpr uint32_t FD_HEAVY_ROW_MIN_ROWS = 5U;
constexpr uint32_t FD_HEAVY_ROW_MAX_SEGMENTS = 16U;
constexpr uint32_t FD_ROUND_PENALTY_PERCENT = 25U;
constexpr uint32_t FD_SINGLE_ROW_ROUND_PENALTY_PERCENT = 10U;
constexpr uint32_t FD_MIN_TILES_PER_SEGMENT = 4U;
constexpr uint32_t FD_MIN_TILES_PER_SEGMENT_FEW_ROWS = 2U;
constexpr uint32_t FD_HEAVY_ROW_GRID_MIN_ROWS = 4U;
constexpr uint32_t FD_HEAVY_ROW_GATE_MIN_BASES = 3U;
constexpr uint32_t FD_SPLIT_CAP_UNLIMITED = 0xFFFFFFFFU;

inline uint64_t FdPlanCost(uint32_t segments, uint32_t coreNum, uint32_t tiles, uint32_t roundPenalty)
{
    const uint32_t cores = std::min(coreNum, segments);
    const uint64_t rounds = (segments + cores - 1U) / cores;
    const uint64_t perRound = rounds * static_cast<uint64_t>(tiles);
    return perRound + (rounds - 1U) * static_cast<uint64_t>(tiles) * roundPenalty / 100U;
}

inline uint32_t FdModelSplit(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum, bool singleWaveOnly,
                             uint32_t splitCap)
{
    if (baseNum == 0U || coreNum < 2U || kvTiles < FD_MIN_AUTO_KV_TILES) {
        return 1U;
    }
    const uint32_t roundPenalty =
        baseNum > coreNum ? 0U : (rowNum <= 1U ? FD_SINGLE_ROW_ROUND_PENALTY_PERCENT : FD_ROUND_PENALTY_PERCENT);
    const bool fewRows = rowNum <= 1U || rowNum >= FD_HEAVY_ROW_MIN_ROWS;
    const uint32_t minTilesPerSegment = fewRows ? FD_MIN_TILES_PER_SEGMENT_FEW_ROWS : FD_MIN_TILES_PER_SEGMENT;
    const auto planCost = [&](uint32_t split) -> uint64_t {
        return FdPlanCost(baseNum * split, coreNum, (kvTiles + split - 1U) / split, roundPenalty);
    };
    const uint64_t baseline = planCost(1U);
    const uint64_t tax = std::max<uint64_t>(1U, static_cast<uint64_t>(kvTiles) * FD_COMBINE_TAX_PERCENT / 100U);
    uint32_t splitCapModel = std::max<uint32_t>(
        2U, std::min<uint32_t>(kvTiles / minTilesPerSegment,
                               std::min<uint32_t>(std::max<uint32_t>(coreNum, 2U), FD_PARTIAL_BUDGET / baseNum)));
    if (splitCap < splitCapModel) {
        splitCapModel = splitCap < 1U ? 1U : splitCap;
    }
    uint32_t bestSplit = 0U;
    uint64_t bestCost = 0U;
    for (uint32_t split = 2U; split <= splitCapModel; ++split) {
        const uint32_t segments = baseNum * split;
        if (singleWaveOnly) {
            const uint32_t cores = std::min(coreNum, segments);
            if (segments > cores) {
                continue;
            }
            if (rowNum >= FD_HEAVY_ROW_MIN_ROWS && segments > FD_HEAVY_ROW_MAX_SEGMENTS) {
                continue;
            }
        }
        const uint64_t cost = planCost(split) + tax;
        if (bestSplit == 0U || cost * 100U < bestCost * 98U) {
            bestSplit = split;
            bestCost = cost;
        }
    }
    if (bestSplit == 0U || bestCost * 100U > baseline * (100U - FD_MIN_GAIN_PERCENT)) {
        return 1U;
    }
    const uint32_t budgetCap = std::max<uint32_t>(FD_PARTIAL_BUDGET / baseNum, 1U);
    const uint32_t totalCap = std::min<uint32_t>(budgetCap, splitCap < 1U ? 1U : splitCap);
    return std::min<uint32_t>(bestSplit, totalCap);
}

// One Q row per base task: the auto schedule only has to balance KV tiles.
inline uint32_t FdSplitCount(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum,
                             uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    const bool singleWaveOnly = kvTiles < FD_SINGLE_WAVE_KV_TILES && baseNum <= coreNum;
    return FdModelSplit(baseNum, coreNum, kvTiles, rowNum, singleWaveOnly, splitCap);
}

// Several Q rows per base task: keep the heavy-row gate of the host tiler.
inline uint32_t FdMultiRowSplitCount(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum,
                                     uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    if (baseNum == 0U || coreNum < 4U || kvTiles < FD_MIN_AUTO_KV_TILES) {
        return 1U;
    }
    if (rowNum >= FD_HEAVY_ROW_GRID_MIN_ROWS && kvTiles < FD_SINGLE_WAVE_KV_TILES &&
        baseNum >= FD_HEAVY_ROW_GATE_MIN_BASES) {
        if (baseNum * 4U > coreNum) {
            return 1U;
        }
        return std::min<uint32_t>(2U, splitCap < 1U ? 1U : splitCap);
    }
    return FdModelSplit(baseNum, coreNum, kvTiles, rowNum, kvTiles < FD_SINGLE_WAVE_KV_TILES && baseNum <= coreNum,
                        splitCap);
}

inline uint32_t FdAutoSplit(uint32_t baseNum, uint32_t coreNum, uint32_t kvTiles, uint32_t rowNum, bool singleRowDecode,
                            uint32_t splitCap = FD_SPLIT_CAP_UNLIMITED)
{
    return singleRowDecode ? FdSplitCount(baseNum, coreNum, kvTiles, rowNum, splitCap)
                           : FdMultiRowSplitCount(baseNum, coreNum, kvTiles, rowNum, splitCap);
}
} // namespace fa950_plan
