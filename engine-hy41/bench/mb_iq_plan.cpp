// CPU-only: exercise changing expert ownership without allocating or launching on a card.
#include "../src/hy41_iq_plan.hpp"
#include "../src/hy41_iq_dense.hpp"
#include <array>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <vector>

using namespace hy41::iq;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("wrong expert ownership, slot contents or pick order");
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) throw std::runtime_error("usage: mb_iq_plan MAIN.gguf ENGRAM.gguf [DFLY.gguf]");
    if (argc == 4) {
        q4e::GgufMin draft(argv[3]);
        for (int c = 0; c < NC; ++c) {
            Draft d(draft, c);
            check(d.out.r0 == c * NVC && d.out.rows == NVC && d.out.cols == 128);
            for (const auto& l : d.layer) {
                check(l.kb.r0 == c * 16 * KVL && l.o.c0 == c * 16 * HD);
                check(l.down.c0 == l.up.r0 && l.up.rows * 2 == 9216);
            }
        }
        std::puts("DFly 2.1 target planes, split projections, confidence and rank-128 correction passed");
    }
    q4e::GgufMin file(argv[1]), table(argv[2]);
    const Model model(file, table);
    const Dense dense(file);
    // Check that splitting K and V assigns exactly one half of the heads,
    // and that both output column ranges follow those same heads.
    for (int i = 0; i < NL; ++i) {
        const DenseLayer a(file, i, 0), b(file, i, 1);
        check(a.kb.r0 == 0 && b.kb.r0 == a.kb.rows && b.kb.r0 * 2 == layer_heads(i) * KVL);
        check(a.vb.r0 == 0 && b.vb.r0 == a.vb.rows && b.o.c0 == b.vb.r0 && b.o.c0 * 2 == layer_heads(i) * HD);
        check(a.fd.cols == b.fd.c0 && b.fd.c0 == b.fg.r0);
        if (ple_index(i) >= 0) check(a.ekv[HC].r0 == HC * N && b.ekv[HC].size() == N * EW);
    }
    std::puts("main/table headers, all dense layer shapes, head splits and Engram metadata passed");
    constexpr int slots = 88;
    Counts counts;
    counts[1][511] = 1000;
    counts[1][397] = 1000;
    std::stringstream text;
    counts.write(text);
    Counts restored;
    restored.read(text);
    Layout hot(restored[1], slots);
    check(hot.fixed[397] == 0 && hot.fixed[511] == 1 && hot.fixed[slots - 2] < 0);
    check(Layout(restored[2], slots).fixed[511] < 0);
    std::array<bool, NE> locations{};
    for (int i = 0; i < NE; ++i) {
        int k = hot.fixed[i] >= 0 ? hot.fixed[i] : slots + hot.host[i];
        check(!locations.at(k));
        locations[k] = true;
    }
    std::stringstream short_file("1 23 12");
    bool rejected = false;
    try { restored.read(short_file); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected);
    {
        Cache shadow(slots);
        shadow.slot[300] = 0;
        int guess[TK] = {397, 511, 300, 400};
        check(shadow.first_miss(hot, guess) == 400);
        shadow.slot[400] = 1;
        check(shadow.first_miss(hot, guess) == -1);
    }
    Layout layout(Counts::Row{}, slots);
    Cache cache(slots);
    Plan plans[2];
    std::array<int, slots> resident{};
    resident.fill(-1);
    auto run = [&](int first, int n, int base, int step) {
        std::vector<int> route(n * TK, -1), seen(n * TK);
        for (int i = first * TK; i < n * TK; ++i) route[i] = (base + step * (i / TK) + i % TK) % NE;
        int copies = 0;
        for (int c = 0; c < NC; ++c) {
            Plan& p = plans[c];
            p.make(route.data(), first, n, layout, c ? nullptr : &cache);
            std::array<bool, NE> used{};
            // All fills may run before any product. No two jobs can depend on different occupants of one slot.
            for (auto j : p.jobs) {
                check(!used[j.id]);
                used[j.id] = true;
                if (j.fetch) {
                    check(!c);
                    ++copies;
                    if (j.slot >= 0) resident.at(j.slot) = j.id;
                }
            }
            for (auto j : p.jobs) {
                check((layout.fixed[j.id] >= 0) == (c == 1));
                if (c) check(layout.fixed[j.id] == j.slot);
                else if (j.slot >= 0) check(resident.at(j.slot) == j.id);
                else check(j.fetch);
                int previous = -1;
                for (int k = j.first; k < j.first + j.n; ++k) {
                    const int i = p.picks.at(k);
                    check(i > previous && route.at(i) == j.id);
                    ++seen.at(i);
                    previous = i;
                }
            }
        }
        for (int i = 0; i < n * TK; ++i) check(seen[i] == int(i >= first * TK));
        return copies;
    };
    check(run(0, 1, 0, 0) == 0);
    check(run(0, 1, slots - 3, 0) == TK - 3);
    check(run(0, 8, slots - 3, 0) == 0);
    check(run(0, 2048, 0, TK) == NE - slots - (TK - 3));
    check(run(1024, 2048, 0, TK) == NE - slots * NC);
    for (int i = 0; i < 150; ++i) run(0, i % 8 + 1, (51 * i) % NE, 13);
    run(1024, 1025, 511, 1);
    layout = hot;
    cache = Cache(slots);
    check(run(0, 1, 511, 0) == 0);
    check(run(0, 4096, 1, TK) == NE - slots);
    check(run(0, 4096, 1, TK) == NE - 2 * slots);
    std::puts("counts, ties, non-contiguous fixed ownership, host packing and 4096-token warm sweep passed");
    std::puts("disjoint coverage, cold/warm transfers, eviction, 2048-token sweep and last-slice offsets passed");
}
