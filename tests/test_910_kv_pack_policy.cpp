// CPU-only forward dispatch boundary tests.
#include <cassert>
#include <initializer_list>
#ifdef FA_V2
// Supply the ASC vocabulary used by kernel_common.hpp for this CPU-only test.
#include <algorithm>
#include <cstdint>
#define __aicore__
using GM_ADDR = uint8_t*;
namespace AscendC::Std {
using std::min;
}
#include "kernel_common.hpp"
using namespace KernelCommon;
#else
#include "fused_task.h"
using namespace fa_pack;
#endif

int main()
{
#ifdef FA_V2
    // Uniform lengths collapse both bounds, including a partial causal Q tile.
    assert(EstimateTndScans(4096, 16384, 2, 2048, 8192, false) == 16);
    assert(EstimateTndScans(514, 1024, 2, 257, 512, true) == VisibleRows(257, 512, true) / 512.0);
    // Empty Q batches reduce the guaranteed active KV count to two batches and one batch respectively.
    assert(EstimateTndScans(2432, 4096, 4, 2048, 1024, false) == 4.75);
    assert(EstimateTndScans(2048, 2048, 2, 2048, 1024, false) == 8);
    assert(EstimateTndScans(0, 1024, 2, 1024, 512, true) == 0);
    // TND can save rows on skewed lengths, but must never enlarge a uniform allocation.
    assert(NzRowsPerHead(4, 65536, 68608, true) == 70144);
    assert(NzRowsPerHead(4, 65536, 68608, false) == 262144);
    assert(NzRowsPerHead(4, 512, 2048, true) == 2048);
    for (uint64_t prefix = 0; prefix < MAX_KV_STACK_LEN; ++prefix) {
        for (uint64_t length : {0, 1, 63, 64, 511, 512, 513, 65536}) {
            const auto start = TndNzOffset(prefix, 1);
            const auto end = TndNzOffset(prefix + length, 2);
            assert(start % MAX_KV_STACK_LEN == 0 && start + length <= end);
        }
    }
#endif
    assert(NzMinScans(72, 1, 512) == 2);
    assert(NzMinScans(72, 2, 512) == 2);
    assert(NzMinScans(192, 1, 131072) == 16);
    assert(NzMinScans(128, 2, 262144) == 16);
    assert(NzMinScans(128, 1, 262143) == 0);
    assert(NzMinScans(128, 1, 262144) == 256);
    assert(NzMinScans(256, 1, 131071) == 0);
    assert(NzMinScans(256, 1, 131072) == 256);
    assert(NzMinScans(256, 2, 131072) == 0);
    assert(!ReuseAtLeast(VisibleRows(1920, 2048, false), 2048, 1, 16));
    assert(ReuseAtLeast(VisibleRows(2048, 2048, false), 2048, 1, 16));
    assert(!ReuseAtLeast(VisibleRows(2048, 30208, true), 30208, 1, 16));
    assert(ReuseAtLeast(VisibleRows(2048, 30720, true), 30720, 1, 16));
    assert(ReuseAtLeast(VisibleRows(2048, 262144, true), 262144, 8, NzMinScans(128, 2, 262144)));
    assert(!ReuseAtLeast(VisibleRows(4096, 262144, true), 262144, 8, 256));
    assert(ReuseAtLeast(VisibleRows(4096, 262144, false), 262144, 8, 256));
    for (int minimum : {2, 16, 256}) {
        assert(ReuseAtLeast(1024 * minimum - 512, 1024, 1, minimum));
        assert(!ReuseAtLeast(1024 * minimum - 513, 1024, 1, minimum));
    }

    // Cross-check the closed form against the prefix visited by each complete Q tile.
    for (int64_t k = 512; k <= 8192; k += 512) {
        for (int64_t q = 128; q <= 8192; q += 128) {
            int64_t visible = 0;
            for (int64_t end = 128; end <= q; end += 128) {
                if (end + k > q) {
                    visible += end + k - q;
                }
            }
            for (int64_t group = 1; group <= 16; ++group) {
                assert(ReuseAtLeast(VisibleRows(q, k, true), k, group, 16) == (visible * group + k / 2 >= 16 * k));
            }
        }
    }
    // Opposite Q/K skew has identical mean lengths but different KV reuse.
    assert(ReuseAtLeast(VisibleRows(4096, 4096, false) + VisibleRows(128, 512, false), 4608, 1, 16));
    assert(!ReuseAtLeast(VisibleRows(4096, 512, false) + VisibleRows(128, 4096, false), 4608, 1, 16));
    assert(!ReuseAtLeast(0, 0, 1, 16));
    assert(VisibleRows(512, 256, true) == 128 + 256);

    // FP16 and BF16 NZ widths are aligned to 16 elements.
    for (int64_t d = 1; d < 256; ++d) {
        assert(NzWidth(d) == (d + 15) / 16 * 16);
    }
    assert(NzWidth(72) == 80);
    assert(NzWidth(192) == 192);
}
