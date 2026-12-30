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
    assert(!EnoughScans(1920, 2048, 1, false, 16));
    assert(EnoughScans(2048, 2048, 1, false, 16));
    assert(!EnoughScans(2048, 30208, 1, true, 16));
    assert(EnoughScans(2048, 30720, 1, true, 16));
    assert(EnoughScans(2048, 262144, 8, true, NzMinScans(128, 2, 262144)));
    assert(!EnoughScans(4096, 262144, 8, true, 256));
    assert(EnoughScans(4096, 262144, 8, false, 256));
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
}
