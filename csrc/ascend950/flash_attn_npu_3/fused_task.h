/*
 * Copyright (c) 2026, Minghua Shen.
 */
#pragma once
#include <cstdint>

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define FA950_TASK_INLINE __forceinline__[host, aicore]
#else
#define FA950_TASK_INLINE inline
#endif

namespace fa950_task {
FA950_TASK_INLINE uint32_t Min(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}
FA950_TASK_INLINE uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}
FA950_TASK_INLINE uint32_t Align16(uint32_t a)
{
    return CeilDiv(a, 16U) * 16U;
}

FA950_TASK_INLINE uint32_t LegacyHeadTile(uint32_t rows, uint32_t group, uint32_t qTile)
{
    uint32_t tile = rows == 0U ? 128U : (128U / rows) / 2U * 2U;
    if (qTile < 128U && rows != 0U) {
        uint32_t cap = 64U / rows;
        tile = Min(tile, cap > 0U ? cap : 1U);
    }
    tile = Min(tile, group);
    if (tile > 2U)
        tile = tile / 2U * 2U;
    return tile > 0U ? tile : 1U;
}

// Use wider head tiles for small-Q decode to avoid repeating a full KV sweep
// for every query head. Odd tiles are useful only for a one-row decode when
// they do not increase the number of head tasks.
FA950_TASK_INLINE uint32_t HeadTile(uint32_t rows, uint32_t group, uint32_t qTile, bool allowOddHeadTile)
{
    uint32_t tile = rows == 0U ? 128U : (128U / rows) / 2U * 2U;
    if (qTile < 128U && rows != 0U) {
        const uint32_t capacity = qTile / rows;
        tile = Min(tile, capacity);
    }
    tile = Min(tile, group);
    if (tile > 2U) {
        const uint32_t even = tile / 2U * 2U;
        if (rows == 1U && allowOddHeadTile) {
            if (CeilDiv(group, tile) >= CeilDiv(group, even)) {
                tile = even;
            }
        } else {
            tile = even;
        }
    }
    return tile > 0U ? tile : 1U;
}

struct Task {
    uint32_t qStart, qRows, headStart, heads;
};

struct Shape {
    uint32_t fullBlocks, fullHeadTile, fullHeadTasks, fullTasks;
    uint32_t tailRows, tailHeadTile, tailHeadTasks, totalTasks;
};

// Task walk order flags shared by host tiling, AICPU metadata and the AICore loop.
//   bit0 S_MAJOR: Q tiles vary fastest, head tasks otherwise
//   bit1 SNAKE:   causal walk from the heaviest Q tile down, with odd waves reversed
//   bit2 CONTIGUOUS: dense unmasked prefill, per-core contiguous task ranges with heads fastest inside a range
//   bit3 LOCAL: group causal tasks by KV working set
constexpr uint32_t TASK_ORDER_S_MAJOR = 1U;
constexpr uint32_t TASK_ORDER_SNAKE = 2U;
constexpr uint32_t TASK_ORDER_CONTIGUOUS = 4U;
constexpr uint32_t TASK_ORDER_LOCAL = 8U; // causal DN, bound the simultaneous KV working set
constexpr uint64_t TASK_ORDER_HEAD_MAJOR_MAX_KV_BYTES = 4ULL << 20;
constexpr uint32_t TASK_ORDER_HEAD_MAJOR_MIN_Q_OVER_KV = 4U;

FA950_TASK_INLINE uint32_t TaskOrderMode(uint32_t maskType, uint32_t maxQSeqlen, uint32_t maxKvSeqlen,
                                         uint32_t embeddingSize)
{
    if (maskType > 1U) {
        return 0U;
    }
    const uint64_t kvBytesPerHead = 4ULL * maxKvSeqlen * embeddingSize;
    const bool headMajor =
        kvBytesPerHead <= TASK_ORDER_HEAD_MAJOR_MAX_KV_BYTES &&
        static_cast<uint64_t>(maxQSeqlen) > static_cast<uint64_t>(TASK_ORDER_HEAD_MAJOR_MIN_Q_OVER_KV) * maxKvSeqlen;
    if (headMajor) {
        return 0U;
    }
    return TASK_ORDER_S_MAJOR | (maskType == 1U ? TASK_ORDER_SNAKE : 0U);
}

// As in FA4, keep a wave on a small group of KV heads when the full K+V
// working set exceeds the L2 budget. This changes traversal, never the grid.
FA950_TASK_INLINE uint32_t CausalDnOrder(uint32_t mode, uint32_t maxQ, uint32_t maxKv, uint32_t dim,
                                        uint32_t kvHeads, uint32_t qTile, uint32_t cores, uint32_t batch)
{
    constexpr uint64_t kvBudget = 128ULL << 20;
    if ((mode & TASK_ORDER_SNAKE) == 0U || cores <= 1U || kvHeads == 0U || qTile == 0U || maxQ <= qTile ||
        cores % kvHeads == 0U || 4ULL * maxKv * dim * kvHeads * batch < kvBudget) {
        return mode;
    }
    const uint32_t tiles = CeilDiv(maxQ, qTile);
    const uint32_t width = (cores + tiles / 2U) / tiles;
    return Min(cores, kvHeads) > (width ? width : 1U) ? mode | TASK_ORDER_LOCAL : mode;
}

// Cap the number of distinct KV heads one task may own without losing a core wave.
//
// Fusing KV heads is only free when the fused grid still fills whole core waves.
// With batch = cores + 1 the fat grid needs a second wave for one leftover task
// and that core then runs two tasks while every other core idles: measured
// B=28 -> 29 decode (GQA 4 KV heads) 25us -> 36us. Walk down from the fat end and
// keep the grid with the best wave fill; ties keep the fatter task, and the fat
// grid is kept outright once it fills a wave (or when narrowing does not buy
// enough fill to pay the extra per-task fixed cost).
// Percent of the launched slots that carry a task (100 == whole core waves).
FA950_TASK_INLINE uint32_t HeadGroupFillPercent(uint32_t batch, uint32_t kvHeads, uint32_t cores, uint32_t groups)
{
    const uint64_t tasks = static_cast<uint64_t>(batch) * CeilDiv(kvHeads, groups);
    const uint64_t waves = (tasks + cores - 1U) / cores;
    return static_cast<uint32_t>(tasks * 100U / (waves * cores));
}

FA950_TASK_INLINE uint32_t HeadGroupBudget(uint32_t batch, uint32_t kvHeads, uint32_t cores)
{
    if (batch == 0U || kvHeads <= 1U || cores < 2U) {
        return 1U;
    }
    const uint64_t parallel = static_cast<uint64_t>(batch) * kvHeads;
    const uint32_t fatGroups = static_cast<uint32_t>(parallel / cores);
    if (fatGroups < 2U) {
        return 1U;
    }
    const uint32_t fat = fatGroups < kvHeads ? fatGroups : kvHeads;
    constexpr uint32_t kFullFillPercent = 90U;
    constexpr uint32_t kMinFillGainPercent = 15U;
    const uint32_t fatFill = HeadGroupFillPercent(batch, kvHeads, cores, fat);
    if (fatFill >= kFullFillPercent) {
        return fat;
    }
    uint32_t best = fat;
    uint32_t bestFill = fatFill;
    for (uint32_t groups = fat - 1U; groups >= 1U; --groups) {
        const uint32_t fill = HeadGroupFillPercent(batch, kvHeads, cores, groups);
        if (fill > bestFill) {
            best = groups;
            bestFill = fill;
        }
        if (groups == 1U) {
            break;
        }
    }
    if (bestFill < fatFill + kMinFillGainPercent) {
        return fat;
    }
    return best;
}

inline uint32_t MultiTileBudget(uint32_t budget, uint32_t groupSize, bool multipleKvTiles)
{
    if (groupSize != 1U || !multipleKvTiles || budget <= 4U) {
        return budget;
    }
    // Retain four independent waves of head work on multi-panel MHA. Each
    // distinct KV head in a task is issued serially, even when its Q is short.
    const uint32_t perWave = CeilDiv(budget, 4U);
    return perWave < 4U ? perWave : 4U;
}

// Zero keeps the original task grid for cached plans, paged caches, SWA,
// D512 and quantized kernels. A positive value selects dense DN task fusion.
inline uint32_t DnGroupBudget(uint32_t batch, uint32_t kvHeads, uint32_t cores, uint32_t group,
                              uint32_t maxKv, uint32_t maskType, bool paged, bool quantized,
                              uint32_t dim, uint32_t dimV)
{
    if (paged || quantized || maskType > 1U || dim > 256U || dimV > 256U) {
        return 0U;
    }
    return MultiTileBudget(HeadGroupBudget(batch, kvHeads, cores), group, maxKv > 128U);
}

// Each KV head must start on a full 16-row fractal in Q, P and L0C.
// Pad the per-head pitch only inside the fused unit, never in GM.
FA950_TASK_INLINE uint32_t DnRowPitch(uint32_t rows, uint32_t group)
{
    const uint32_t alignment = 16U / Min(16U, group & (0U - group));
    return CeilDiv(rows, alignment) * alignment;
}

FA950_TASK_INLINE uint32_t HeadTasks(uint32_t heads, uint32_t group, uint32_t tile)
{
    return tile > group ? CeilDiv(heads, tile) : (heads / group) * CeilDiv(group, tile);
}

FA950_TASK_INLINE Shape MakeShape(uint32_t q, uint32_t heads, uint32_t kvHeads, uint32_t qTile, uint32_t batch,
                                  uint32_t cores, bool fixedLayout, bool quantized = false, bool allowCrossGroup = true,
                                  bool tinyKv = false, uint32_t dnBudget = 0U)
{
    const uint32_t group = heads / kvHeads;
    Shape s{};
    s.fullBlocks = quantized ? CeilDiv(q, qTile) : q / qTile;
    s.fullHeadTile = quantized ? LegacyHeadTile(q, group, qTile) : HeadTile(q, group, qTile, true);
    s.fullHeadTasks = HeadTasks(heads, group, s.fullHeadTile);
    s.fullTasks = s.fullBlocks * s.fullHeadTasks;
    s.tailRows = quantized ? 0U : q % qTile;
    s.tailHeadTile =
        s.tailRows ? (quantized ? LegacyHeadTile(s.tailRows, group, qTile) : HeadTile(s.tailRows, group, qTile, true))
                   : 1U;
    if (dnBudget != 0U) {
        s.tailHeadTasks = s.tailRows ? HeadTasks(heads, group, s.tailHeadTile) : 0U;
        if (s.tailRows && dnBudget > 1U && group <= qTile / s.tailRows) {
            // DN emits one FixPipe per merged unit. Never split a KV group.
            const uint32_t pitch = DnRowPitch(s.tailRows, group);
            const uint32_t capacity = Min(64U, qTile) / (pitch * group);
            const uint32_t limit = Min(capacity, Min(dnBudget, CeilDiv(32U, group)));
            if (limit > 1U) {
                const uint32_t groups = CeilDiv(kvHeads, CeilDiv(kvHeads, limit));
                s.tailHeadTile = groups * group;
                s.tailHeadTasks = CeilDiv(kvHeads, groups);
            }
        }
        s.totalTasks = s.fullTasks + s.tailHeadTasks;
        return s;
    }
    // On 950, serial segment GEMMs can outweigh vector fusion for a long-Q
    // tail. Keep cross-group fusion for short Q; GQA tails still merge within
    // their KV group. Cross-group fusion merges *distinct* KV heads, so for
    // MHA (group == 1) it only pays off when a task carries a single KV tile:
    // then the per-task fixed cost (offsets, mask setup, task bookkeeping) is
    // what dominates, and merging heads cuts the task count instead of turning
    // a load-bound kernel into a slower serial-segment one (measured 0.73 ->
    // 1.02 ms for short-Q x long-KV MHA). Long-KV MHA keeps one head per task.
    if (s.tailRows && q < qTile && batch >= cores && allowCrossGroup && (group > 1U || tinyKv)) {
        // Each KV segment has its own 16-row-aligned Q/P storage. Effective
        // rows remain compact in UB; both AIVs are bounded by 64 state rows.
        const uint32_t groups = Min(kvHeads, qTile / Align16(s.tailRows * group));
        if (groups > 1U) {
            // Task size trades per-task fixed cost against last-wave fill: a
            // task always reads every KV head it owns exactly once, so tile
            // granularity changes nothing but quantisation. Walk from the
            // largest tile the 128-row budget allows down to one KV group and
            // keep the first size whose launch fills at least 90% of the slots.
            // Ragged tiles (heads not a multiple of the tile) are skipped: the
            // short last task leaves its core idle for a whole wave.
            const uint32_t maxGroups = CeilDiv(kvHeads, CeilDiv(kvHeads, groups));
            uint32_t tile = group;
            for (uint32_t k = maxGroups; k >= 1U; --k) {
                const uint32_t cand = k * group;
                if (k > 1U && heads % cand != 0U) {
                    continue;
                }
                const uint32_t tasks = batch * CeilDiv(heads, cand);
                const uint32_t waves = CeilDiv(tasks, cores);
                if (static_cast<uint64_t>(tasks) * 10U >= static_cast<uint64_t>(waves) * cores * 9U) {
                    tile = cand;
                    break;
                }
            }
            s.tailHeadTile = tile;
        }
    }
    s.tailHeadTasks = s.tailRows ? HeadTasks(heads, group, s.tailHeadTile) : 0U;
    if (fixedLayout && group == 1U && s.tailHeadTasks && s.fullTasks + s.tailHeadTasks <= cores + 2U) {
        s.tailHeadTile = Min(s.tailHeadTile, 2U);
        s.tailHeadTasks = HeadTasks(heads, group, s.tailHeadTile);
    }
    s.totalTasks = s.fullTasks + s.tailHeadTasks;
    return s;
}

FA950_TASK_INLINE Shape FdShape(uint32_t q, uint32_t heads, uint32_t kvHeads, uint32_t qTile, bool quantized)
{
    // Each split reads one KV head. Keep the base grid independent of the active core count.
    return MakeShape(q, heads, kvHeads, qTile, 1U, 1U, false, quantized, false);
}

FA950_TASK_INLINE Task Decode(const Shape& s, uint32_t index, uint32_t q, uint32_t heads, uint32_t kvHeads,
                              uint32_t qTile, uint32_t orderMode = 0U, uint32_t cores = 0U, uint32_t batchIndex = 0U)
{
    const uint32_t group = heads / kvHeads;
    const bool tail = index >= s.fullTasks;
    const uint32_t tile = tail ? s.tailHeadTile : s.fullHeadTile;
    uint32_t headTask = 0U;
    uint32_t qBlock = 0U;
    if (tail) {
        headTask = index - s.fullTasks;
        qBlock = s.fullBlocks;
    } else if (s.fullTasks < cores && s.fullBlocks > 1U && group == 1U &&
               (orderMode & (TASK_ORDER_SNAKE | TASK_ORDER_LOCAL)) != 0U) {
        headTask = index / s.fullBlocks;
        qBlock = index % s.fullBlocks;
        if ((batchIndex & 1U) != 0U) {
            qBlock = s.fullBlocks - 1U - qBlock;
        }
    } else if ((orderMode & TASK_ORDER_LOCAL) != 0U && s.fullBlocks > 1U && cores > 1U) {
        // Mirror complete odd waves as in SNAKE, then walk Q descending inside
        // each head group. The last group can be narrower than a full group.
        const uint32_t wave = index / cores;
        const bool mirror = (wave & 1U) != 0U && (wave + 1U) * cores <= s.fullTasks;
        const uint32_t p = mirror ? wave * cores + (cores - 1U - index % cores) : index;
        const uint32_t rounded = (cores + s.fullBlocks / 2U) / s.fullBlocks;
        const uint32_t width = Min(s.fullHeadTasks, rounded ? rounded : 1U);
        const uint32_t first = p / (s.fullBlocks * width) * width;
        const uint32_t active = Min(width, s.fullHeadTasks - first);
        const uint32_t offset = p - first * s.fullBlocks;
        qBlock = s.fullBlocks - 1U - offset / active;
        headTask = first + offset % active;
        if (s.fullTasks < cores && (batchIndex & 1U) != 0U) {
            qBlock = s.fullBlocks - 1U - qBlock;
        }
    } else if ((orderMode & TASK_ORDER_SNAKE) != 0U && cores > 1U && s.fullBlocks > 1U) {
        // A batch can begin partway through a wave. Pair heavy and light
        // tiles on the actual core, reversing incomplete final layers in place.
        uint32_t p = index;
        if (s.fullTasks >= cores) {
            const uint32_t rem = s.fullTasks % cores;
            const uint32_t layer = index / cores;
            const uint32_t lane = index % cores;
            if (layer < s.fullTasks / cores) {
                const uint32_t core = ((batchIndex % cores) * rem + lane) % cores;
                const uint32_t pos = ((layer + batchIndex) & 1U) ? cores - 1U - core : core;
                p = layer * cores + pos;
            } else {
                p = layer * cores + rem - 1U - lane;
            }
        }
        qBlock = s.fullBlocks - 1U - p / s.fullHeadTasks;
        if (s.fullTasks < cores && (batchIndex & 1U) != 0U) {
            qBlock = s.fullBlocks - 1U - qBlock;
        }
        headTask = p % s.fullHeadTasks;
    } else {
        const bool qFirst = (orderMode & TASK_ORDER_S_MAJOR) != 0U && s.fullBlocks > 1U;
        headTask = qFirst ? index / s.fullBlocks : index % s.fullHeadTasks;
        qBlock = qFirst ? index % s.fullBlocks : index / s.fullHeadTasks;
    }
    Task t{};
    t.qStart = qBlock * qTile;
    t.qRows = Min(qTile, q - t.qStart);
    if (tile > group) {
        t.headStart = headTask * tile;
        t.heads = Min(tile, heads - t.headStart);
    } else {
        const uint32_t perGroup = CeilDiv(group, tile);
        const uint32_t inGroup = headTask % perGroup * tile;
        t.headStart = headTask / perGroup * group + inGroup;
        t.heads = Min(tile, group - inGroup);
    }
    return t;
}
} // namespace fa950_task
#undef FA950_TASK_INLINE
