// CPU-only forward dispatch boundary tests.
#include <cassert>
#include <initializer_list>
#include "fused_task.h"

int main()
{
    using namespace fa_pack;
    assert(NzMinScans(72, 1, 512) == 2);
    assert(NzMinScans(72, 2, 512) == 2);
    assert(NzMinScans(192, 1, 131072) == 16);
    assert(NzMinScans(128, 2, 262144) == 16);
    assert(NzMinScans(128, 1, 262143) == 0);
    assert(NzMinScans(128, 1, 262144) == 256);
    assert(NzMinScans(256, 1, 131071) == 0);
    assert(NzMinScans(256, 1, 131072) == 256);
    assert(NzMinScans(256, 2, 131072) == 0);
    // Only multi-head, unmasked dense MHA uses the new full-tile scan thresholds.
    for (int d : {64, 72, 128, 192, 256}) {
        for (int k : {8192, 131072, 262144}) {
            assert(NzMinScans(d, 1, k, true) == NzMinScans(d, 1, k));
        }
    }
    for (int d = 8; d < 256; d += 8) {
        const uint32_t minimum = d % 16 != 0 ? 4 : (d == 128 ? 16 : 8);
        assert(NzMinScans(d, 2, 2049, true) == minimum);
        assert(NzMinScans(d, 2, 2049) == (d % 16 != 0 ? 2 : 16));
    }
    for (int h : {31, 32, 33, 63, 64, 65, 96, 128, 256}) {
        assert(NzMinScans(256, h, 65536, true) == (h % 32 == 0 ? 64 : 0));
        assert(NzMinScans(256, h, 65537, true) == 0);
        assert(NzMinScans(256, h, 65536) == 0);
    }
    for (int minimum : {4, 8, 16, 64}) {
        assert(!EnoughScans(128 * minimum - 1, 2049, 1, false, minimum));
        assert(EnoughScans(128 * minimum, 2049, 1, false, minimum));
    }
    assert(!EnoughScans(1920, 2048, 1, false, 16));
    assert(EnoughScans(2048, 2048, 1, false, 16));
    assert(!EnoughScans(2048, 30208, 1, true, 16));
    assert(EnoughScans(2048, 30720, 1, true, 16));
    assert(EnoughScans(2048, 262144, 8, true, NzMinScans(128, 2, 262144)));
    assert(!EnoughScans(4096, 262144, 8, true, 256));
    assert(EnoughScans(4096, 262144, 8, false, 256));
    for (int minimum : {2, 4, 8, 16, 64, 256}) {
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
                assert(EnoughScans(q, k, group, true, 16) == (visible * group + k / 2 >= 16 * k));
            }
        }
    }
    // Opposite Q/K skew has identical mean lengths but different KV reuse.
    assert(ReuseAtLeast(VisibleRows(4096, 4096, false) + VisibleRows(128, 512, false), 4608, 1, 16));
    assert(!ReuseAtLeast(VisibleRows(4096, 512, false) + VisibleRows(128, 4096, false), 4608, 1, 16));
    assert(!ReuseAtLeast(0, 0, 1, 16));
    assert(VisibleRows(512, 256, true) == 128 + 256);

    // Dense inputs always use the same C0 pitch, irrespective of head count.
    for (int64_t d = 1; d < 256; ++d) {
        assert(NzWidth(d) % C0 == 0 && NzWidth(d) >= d && NzWidth(d) - d < C0);
    }
    assert(NzWidth(72) == 80);
    assert(NzWidth(192) == 192);
    using fa_fused::WaveCores;
    assert(WaveCores(0, 32) == 0);
    assert(WaveCores(20, 0) == 20);
    assert(WaveCores(20, 12) == 20); // Caller owns the single-wave policy.
    assert(WaveCores(20, 24) == 12);
    assert(WaveCores(20, 40) == 20);
    assert(WaveCores(20, 42) == 14);
    assert(WaveCores(20, 361) == 19);
    assert(WaveCores(20, 362) == 20);
    assert(WaveCores(28, 64) == 22);
    for (uint32_t cores = 1; cores <= 64; ++cores) {
        for (uint32_t tasks = cores + 1; tasks <= cores * cores + 1; ++tasks) {
            const uint32_t active = WaveCores(cores, tasks);
            const uint32_t waves = (tasks + cores - 1) / cores;
            assert(active <= cores && active * waves >= tasks);
            assert((active - 1) * waves < tasks);
        }
    }
}
