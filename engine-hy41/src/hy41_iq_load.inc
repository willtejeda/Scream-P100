// Included in Engine for the GGUF test runner only. Both paths use the same
// scaled FP16 dense kernels, KV, attention, HC, shared experts and exchanges.
iq::Device iq_device[NC];
std::vector<iq::Cache> iq_cache;

void iq_dense(Card& C, const q4e::GgufMin& file, const iq::Dense& model) {
    auto vec = [&](iq::View v) {
        std::vector<float> x(v.size());
        for (int i = 0; i < v.rows; ++i) {
            if (v.c0 || v.cols != v.t->ne[0]) {
                std::vector<float> row(v.t->ne[0]);
                iq::row(*v.t, v.r0 + i, row.data());
                std::copy_n(row.data() + v.c0, v.cols, x.data() + i * v.cols);
            } else iq::row(*v.t, v.r0 + i, x.data() + i * v.cols);
        }
        return C.up(x.data(), x.size());
    };
    auto mix = [&](const iq::Mix& m) { return HcW{vec(m.fn), vec(m.scale), vec(m.base)}; };
    auto mat = [&](iq::View v) {
        Mat m;
        m.rows = v.rows, m.cols = v.cols;
        std::vector<float> scales(v.rows);
        std::vector<uint16_t> w(v.size());
        par_for((v.rows + 255) / 256, 4, [&](int k) {
            std::vector<float> row(v.t->ne[0]);
            for (int r = 256 * k; r < std::min(v.rows, 256 * (k + 1)); ++r) {
                iq::row(*v.t, v.r0 + r, row.data());
                const float* x = row.data() + v.c0;
                float mx = 0;
                for (int j = 0; j < v.cols; ++j) mx = std::max(mx, std::abs(x[j]));
                int e = 0;
                std::frexp(mx, &e);
                const float mul = std::ldexp(1.f, -e);
                scales[r] = std::ldexp(1.f, e);
                for (int j = 0; j < v.cols; ++j) w[size_t(r) * v.cols + j] = half(x[j] * mul);
            }
        });
        m.w = C.up(w.data(), w.size()), m.rs = C.up(scales.data(), scales.size());
        return m;
    };
    for (int il = 0; il < lim; ++il) {
        const iq::DenseLayer v(file, il, C.c);
        Layer& l = C.L[il];
        l.hca = mix(v.attn), l.hcf = mix(v.ffn);
        l.an = vec(v.an), l.ao = vec(v.ao), l.fn = vec(v.fn), l.fo = vec(v.fo);
        l.qa = mat(v.qa), l.kva = mat(v.kva), l.qn = vec(v.qn), l.cn = vec(v.cn), l.sink = vec(v.sink);
        l.qb = mat(v.qb), l.gate = mat(v.gate), l.o = mat(v.o), l.kb = mat(v.kb), l.vb = mat(v.vb);
        if (sparse_layer(il)) {
            l.ik = mat(v.ik), l.ikn = vec(v.ikn), l.iqb = mat(v.iqb), l.iwp = mat(v.iwp);
            l.ix = IxW{vec(v.value), vec(v.key_gate), vec(v.ape), vec(v.norm)};
            l.ivg = (float*) C.dalloc(IVR * 2 * IXD * 4);
        } else {
            l.cache = (__half*) C.dalloc(RING * KROW * 2);
            CK(cudaMemset(l.cache, 0, RING * KROW * 2));
        }
        if (!il) l.fg = mat(v.fg), l.fu = mat(v.fu), l.fd = mat(v.fd);
        else {
            l.router = mat(v.router), l.bias = vec(v.bias), l.rdown = mat(v.rdown), l.rup = mat(v.rup);
            l.sg = mat(v.fg), l.su = mat(v.fu), l.sd = mat(v.fd);
        }
        if (ple_index(il) >= 0) {
            for (int k = 0; k <= HC; ++k) l.ekv[k] = mat(v.ekv[k]);
            l.ern = vec(v.ern), l.eg = EgW{vec(v.eb), vec(v.eg), vec(v.gamma), vec(v.scale)};
        }
    }
    C.hch = mix(model.mix), C.onorm = vec(model.norm), C.head = mat(model.head.rows_at(C.c * NVC, NVC));
}

void iq_allocate(Card& C, const iq::Model& model) {
    using namespace iq;
    Device& D = iq_device[C.c];
    size_t largest = 0;
    for (int il = 1; il < lim; ++il) {
        const auto e = model.expert(il, 0);
        auto& L = D.layer[il];
        L.gate = e.gate.type, L.down = e.down.type;
        L.down_offset = e.gate.bytes() + e.up.bytes();
        L.stride = L.down_offset + e.down.bytes();
        L.base = (uint8_t*) C.dalloc(a.slots * L.stride);
        largest = std::max(largest, L.stride);
    }
    constexpr int np = MaxChunk * TK, nt = NE + np / Batch;
    D.grid = C.up(&grids(), 1);
    D.hpicks = hmap<int>(np), D.picks = (int*) C.dalloc(np * sizeof(int));
    D.htiles = hmap<Tile>(nt), D.tiles = (Tile*) C.dalloc(nt * sizeof(Tile));
    D.y = (float*) C.dalloc(size_t(np) * LAT * 4);
    D.hidden = (__half*) C.dalloc(size_t(np) * FE * 2);
    for (int i = 0; i < 2; ++i) {
        if (!C.c) D.stage[i] = (uint8_t*) C.dalloc(Stage * largest);
        CK(cudaEventCreateWithFlags(D.ready + i, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(D.done + i, cudaEventDisableTiming));
    }
    C.pool = (uint8_t*) C.dalloc(kv_place(C, false));
    C.kv_cap = a.ctx;
    CK(cudaMemset(C.pool, 0, kv_place(C, true)));
    const size_t bytes = chunk_place(C, MaxChunk, nullptr, 0);
    auto* base = (uint8_t*) C.dalloc(bytes);
    CK(cudaMemset(base, 0, bytes));
    chunk_place(C, MaxChunk, base, 0);
    size_t free, total;
    CK(cudaMemGetInfo(&free, &total));
    std::fprintf(stderr, "card %d: allocations %.3f GiB, %.0f MiB free\n", C.c, C.vram / 1073741824., free / 1048576.);
}

void iq_load() {
    const double start = now_s();
    q4e::GgufMin file(a.model);
    eg.reset(new q4e::GgufMin(a.engram));
    const iq::Model model(file, *eg);
    const iq::Dense dense(file);
    et = &model.engram, tmap = dense.token_map;
    madvise((void*) (uintptr_t(et->data) & ~4095ul), et->nbytes, MADV_RANDOM);
    // Never start the stock CPU dispatchers, speculative copies or quarter-table lock.
    warm = guesses = turn = chain = keep = read_cpu = 0;
    CpuExperts::helpers = 0;
    helper_cpus = cores = my_cpus();
    size_t pinned = dense.embedding.t->nbytes;
    for (int il = 1; il < lim; ++il) {
        const auto e = model.expert(il, 0);
        pinned += (NE - a.slots) * (e.gate.bytes() + e.up.bytes() + e.down.bytes());
    }
    std::fprintf(stderr, "pinned weights %.3f GiB; fixed IDs [0,%d) on card 1\n", pinned / 1073741824., a.slots);
    if (meminfo("MemAvailable:") < pinned / 1e9 + 4.) throw std::runtime_error("hy41: insufficient available RAM with 4 GB reserve");
    for (int c = 0; c < NC; ++c) {
        Card& C = K[c];
        C.dev = C.c = c, C.L.resize(NL);
        CK(cudaSetDevice(c));
        CK(cudaStreamCreate(&C.s)), CK(cudaStreamCreate(&C.cp));
        iq_dense(C, file, dense);
        buffers(C);
    }
    inboxes();
    chunk_host(iq::MaxChunk);
    lent = iq::MaxChunk; // separate chunk arena; neither the KV nor the cache lends slots
    for (Card& C : K) {
        CK(cudaSetDevice(C.dev));
        iq_allocate(C, model);
    }
    auto pin = [&](size_t n) {
        uint8_t* p;
        CK(cudaHostAlloc(&p, n, cudaHostAllocPortable));
        ram.push_back({p, n, 1, 0});
        return p;
    };
    CK(cudaSetDevice(0));
    hemb = hmap<float>(TW * N), hrow = hmap<float>(NPLE * TW * EW), hpos = hmap<int>(TW), hef = hmap<unsigned>(NPLE * 16);
    emb = (uint8_t*) std::memcpy(pin(dense.embedding.t->nbytes), dense.embedding.t->data, dense.embedding.t->nbytes);
    // Interleave gate, up, down without a full converted host/file copy. Read
    // each component sequentially, dropping mapped pages once the copies finish.
    CK(cudaSetDevice(1));
    iq_cache.reserve(lim - 1);
    for (int il = 1; il < lim; ++il) {
        iq_cache.emplace_back(a.slots);
        auto& L = iq_device[0].layer[il];
        L.host = pin((NE - a.slots) * L.stride);
        const auto e = model.expert(il, 0);
        size_t off = 0;
        for (const auto& m : {e.gate, e.up, e.down}) {
            const size_t n = m.bytes();
            for (int id = 0; id < a.slots; ++id)
                CK(cudaMemcpy(iq_device[1].layer[il].base + id * L.stride + off, m.data + id * n, n, cudaMemcpyHostToDevice));
            for (int id = a.slots; id < NE; ++id)
                std::memcpy(L.host + (id - a.slots) * L.stride + off, m.data + id * n, n);
            const uintptr_t p = (uintptr_t(m.data) + 4095) & ~4095ul;
            madvise((void*) p, (uintptr_t(m.data) + NE * n - p) & ~4095ul, MADV_DONTNEED);
            off += n;
        }
    }
    CK(cudaSetDevice(0));
    for (int i = 1; i < 6; ++i) th.emplace_back([this, i] {
        if (i == 1) CK(cudaSetDevice(1));
        worker(i);
    });
    std::fprintf(stderr, "hy41: ready after %.2f s\n", now_s() - start);
}

// The router has finished copying sel before entry. It is downstream of the
// preceding layer's work on every compute lane, so the host plan is reusable.
void iq_products(Card& C, int il, int first, int T, const int* sel, const __half* x, const float* xs, const float* w, float* out) {
    using namespace iq;
    Device& D = iq_device[C.c];
    const auto& L = D.layer[il];
    auto& p = D.plan;
    p.make(sel, first, T, a.slots, C.c ? nullptr : &iq_cache[il - 1]);
    const size_t begin = size_t(first) * TK * LAT;
    CK(cudaMemsetAsync(D.y + begin, 0, size_t(T - first) * TK * LAT * 4, C.s));
    if (!p.picks.empty()) {
        const size_t bytes = p.picks.size() * sizeof(int);
        std::memcpy(D.hpicks, p.picks.data(), bytes);
        CK(cudaMemcpyAsync(D.picks, D.hpicks, bytes, cudaMemcpyHostToDevice, C.s));
    }
    const Work arg{D.grid, D.picks, x, xs, w, D.hidden, D.y, int(L.down_offset)};
    int nt = 0, ring = 0;
    for (size_t k = 0; k < p.jobs.size();) {
        const int start = nt;
        const bool fetch = p.jobs[k].fetch;
        if (fetch) wait_on(C.cp, D.done[ring]);
        int n = 0;
        do {
            const auto& j = p.jobs[k++];
            uint8_t* dest = j.slot < 0 ? D.stage[ring] + n * L.stride : L.base + j.slot * L.stride;
            if (fetch) {
                CK(cudaMemcpyAsync(dest, L.host + (j.id - a.slots) * L.stride, L.stride, cudaMemcpyHostToDevice, C.cp));
                D.bytes += L.stride, ++D.copies, D.misses += j.n;
            } else D.hits += j.n;
            for (int b = 0; b < j.n; b += Batch) D.htiles[nt++] = {dest, j.first + b, std::min(Batch, j.n - b)};
            ++n;
        } while (k < p.jobs.size() && p.jobs[k].fetch == fetch && (!fetch || n < Stage));
        CK(cudaMemcpyAsync(D.tiles + start, D.htiles + start, (nt - start) * sizeof(Tile), cudaMemcpyHostToDevice, C.s));
        if (fetch) CK(cudaEventRecord(D.ready[ring], C.cp)), wait_on(C.s, D.ready[ring]);
        iq::products(D.tiles + start, nt - start, arg, L.gate, L.down, T <= TW, C.s);
        if (fetch) CK(cudaEventRecord(D.done[ring], C.s)), ring ^= 1;
    }
    iq::reduce<<<T - first, 256, 0, C.s>>>(D.y + begin, out + size_t(first) * LAT);
    CK(cudaGetLastError());
}
void iq_window(Card& C, int il, int T) {
    auto& P = P_[C.c];
    Layer& l = C.L[il];
    k_route_pf<<<T, 512, 0, C.s>>>(C.logit, l.bias, C.rt.sel, C.rt.w);
    CK(cudaMemcpyAsync(P.hsel, C.rt.sel, size_t(T) * TK * 4, cudaMemcpyDeviceToHost, C.s));
    CK(cudaEventRecord(P.ev_s[0], C.s));
    half_rows<1>(C, C.lat, LAT, LAT, T, C.rt.x16, LAT, C.rt.xs);
    MvB b;
    b.add(l.sg, C.xn, N, C.gu, FEC), b.add(l.su, C.xn, N, C.gu + T * FEC, FEC);
    mv(C, b, T);
    shared_down(C, il, T);
    CK(cudaEventSynchronize(P.ev_s[0]));
    iq_products(C, il, 0, T, P.hsel, C.rt.x16, C.rt.xs, C.rt.w, C.moe);
    b.add(l.rup, C.moe, LAT, C.part, N);
    mv(C, b, T);
}
void iq_chunk(Card& C, int il, int first) {
    auto& P = P_[C.c];
    for (size_t i = first / SL; i < sl.size(); ++i) CK(cudaEventSynchronize(P.ev_s[i]));
    iq_products(C, il, first, cT, P.hsel, P.lat16, P.ls, P.w, P.moe);
}
