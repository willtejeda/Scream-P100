// One cache per layer on card 0. Card 1 has fixed experts [0, slots), no host copies.
#pragma once
#include "hy41_shapes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace hy41::iq {
struct Cache {
    std::array<int, NE> slot;
    std::array<float, NE> heat{};
    std::vector<int> owner;
    explicit Cache(int n) : owner(n, -1) { slot.fill(-1); }
};
struct Job { int id, first, n, slot; bool fetch; };
struct Plan {
    std::vector<int> picks;
    std::vector<Job> jobs;
    // Every distinct expert runs once. Uncached jobs at the end can reuse a small staging ring.
    void make(const int* sel, int first, int tokens, int slots, Cache* cache) {
        std::array<int, NE> count{}, next{};
        jobs.clear();
        for (int p = first * TK; p < tokens * TK; ++p) {
            const int e = sel[p];
            if (unsigned(e) >= NE) throw std::runtime_error("hy41: invalid router output");
            if ((e >= slots) == bool(cache)) ++count[e];
        }
        const int n = tokens - first;
        const float decay = std::pow(0.985f, float(n));
        int total = 0;
        for (int e = 0; e < NE; ++e) {
            if (cache) cache->heat[e] = decay * cache->heat[e] + (1.f - decay) * count[e] / n;
            if (!count[e]) continue;
            const int slot = cache ? cache->slot[e] : e;
            jobs.push_back({e, total, count[e], slot, slot < 0});
            next[e] = total;
            total += count[e];
        }
        picks.resize(total);
        for (int p = first * TK; p < tokens * TK; ++p) {
            const int e = sel[p];
            if (count[e]) picks[next[e]++] = p;
        }
        if (!cache) return;
        std::sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
            if (a.fetch != b.fetch) return !a.fetch;
            return cache->heat[a.id] > cache->heat[b.id];
        });
        // Don't evict an expert used in this pass, including newly admitted ones.
        for (Job& j : jobs) if (j.fetch) {
            int best = -1;
            float low = cache->heat[j.id];
            for (int s = 0; s < slots; ++s) {
                const int old = cache->owner[s];
                if (old < 0) { best = s; break; }
                if (!count[old] && cache->heat[old] < low) low = cache->heat[old], best = s;
            }
            if (best < 0) break;
            const int old = cache->owner[best];
            if (old >= 0) cache->slot[old] = -1;
            cache->owner[best] = j.id;
            cache->slot[j.id] = j.slot = best;
        }
    }
};
} // namespace hy41::iq
