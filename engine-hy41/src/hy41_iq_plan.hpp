// Card 1 has a fixed shard per layer; card 0 caches the complement.
#pragma once
#include "hy41_shapes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace hy41::iq {
struct Counts {
    using Row = std::array<int64_t, NE>;
    std::array<Row, NL> rows{};
    Row& operator[](int il) { return rows[il]; }
    // One line per MoE layer: layer number followed by counts in expert-ID order.
    void write(std::ostream& out) const {
        for (int il = 1; il < NL; ++il) {
            out << il;
            for (auto n : rows[il]) out << ' ' << n;
            out << '\n';
        }
    }
    void read(std::istream& in) {
        for (int il = 1; il < NL; ++il) {
            int k;
            if (!(in >> k) || k != il) throw std::runtime_error("expected expert counts for layer " + std::to_string(il));
            for (auto& n : rows[il]) if (!(in >> n) || n < 0) throw std::runtime_error("invalid expert count");
        }
        if (!(in >> std::ws).eof()) throw std::runtime_error("extra expert counts");
    }
};
struct Layout {
    std::array<int, NE> fixed, host;
    Layout(const Counts::Row& counts, int slots) {
        std::array<int, NE> order;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return counts[i] > counts[j]; });
        fixed.fill(-1);
        for (int s = 0; s < slots; ++s) fixed[order[s]] = s;
        int n = 0;
        for (int e = 0; e < NE; ++e) host[e] = fixed[e] < 0 ? n++ : -1;
    }
};
struct Cache {
    std::array<int, NE> slot;
    std::array<float, NE> heat{};
    std::vector<int> owner;
    explicit Cache(int n) : owner(n, -1) { slot.fill(-1); }
    int first_miss(const Layout& layout, const int* predicted) const {
        for (int k = 0; k < TK; ++k) {
            const int id = predicted[k];
            if (unsigned(id) >= NE) throw std::runtime_error("hy41: invalid predicted expert");
            if (layout.fixed[id] < 0 && slot[id] < 0) return id;
        }
        return -1;
    }
};
struct Job { int id, first, n, slot; bool fetch; };
struct Plan {
    std::vector<int> picks;
    std::vector<Job> jobs;
    // Every distinct expert runs once. Uncached jobs at the end can reuse a small staging ring.
    void make(const int* sel, int first, int tokens, const Layout& layout, Cache* cache) {
        std::array<int, NE> count{}, next{};
        jobs.clear();
        for (int p = first * TK; p < tokens * TK; ++p) {
            const int e = sel[p];
            if (unsigned(e) >= NE) throw std::runtime_error("hy41: invalid router output");
            if ((layout.fixed[e] < 0) == bool(cache)) ++count[e];
        }
        const int n = tokens - first;
        const float decay = std::pow(0.985f, float(n));
        int total = 0;
        for (int e = 0; e < NE; ++e) {
            if (cache) cache->heat[e] = decay * cache->heat[e] + (1.f - decay) * count[e] / n;
            if (!count[e]) continue;
            const int slot = cache ? cache->slot[e] : layout.fixed[e];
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
            for (int s = 0; s < (int) cache->owner.size(); ++s) {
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
