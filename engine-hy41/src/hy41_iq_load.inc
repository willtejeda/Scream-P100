// Included in Engine for GGUF serving and benchmarks. Both paths use the same
// scaled FP16 dense kernels, KV, attention, HC, shared experts and exchanges.
iq::Device iq_device[NC];
std::vector<iq::Cache> iq_cache;
std::vector<iq::Layout> iq_layout;
std::unique_ptr<iq::Counts> iq_counts;
int iq_batch = env_i("HY41_IQ_BATCH", 2), iq_warps = env_i("HY41_IQ_WARPS", 4);
int iq_profile = env_i("HY41_IQ_PROFILE", 0);
// Card 0 only. A wrong prediction must not change admission, replacement or routing.
int iq_guess = env_i("HY41_IQ_GUESS", 0), predicted_id = -1;
uint8_t* predicted_bytes = nullptr;
size_t predicted_copies = 0, predicted_used = 0;
void iq_predict(Card& C, int il) {
    Layer& l = C.L[il];
    MvB b;
    b.add(l.router, C.xg, N, C.logit, NE);
    mv(C, b, 1);
    k_route_pf<<<1, 512, 0, C.s>>>(C.logit, l.bias, C.rt.sel, C.rt.w);
    CK(cudaMemcpyAsync(P_[0].hsel, C.rt.sel, TK * sizeof(int), cudaMemcpyDeviceToHost, C.s));
    CK(cudaEventRecord(P_[0].ev_s[0], C.s));
}
void iq_prefetch(Card& C, int il) {
    CK(cudaEventSynchronize(P_[0].ev_s[0]));
    const auto& layout = iq_layout[il - 1];
    predicted_id = iq_cache[il - 1].first_miss(layout, P_[0].hsel);
    if (predicted_id < 0) return;
    auto& d = iq_device[0];
    const auto& l = d.layer[il];
    CK(cudaMemcpyAsync(predicted_bytes, l.host + layout.host[predicted_id] * l.stride,
                       l.stride, cudaMemcpyHostToDevice, C.cp));
    ++predicted_copies, ++d.copies, d.bytes += l.stride;
}
std::unique_ptr<iq::Profile> iq_times;
void iq_elapsed() {
    auto& q = *iq_times;
    for (int il = 1; il < lim; ++il) for (int k = 0; k < q.used[il]; ++k) {
        auto& t = q.transfers[il][k];
        float ms;
        CK(cudaEventElapsedTime(&ms, t.before, t.after));
        q.dma += ms;
        CK(cudaEventElapsedTime(&ms, t.wait, t.resume));
        q.wait += ms;
    }
    ++q.windows;
}
void iq_stats(const char* phase) {
    auto& x = iq_device[0];
    auto& y = iq_device[1];
    const size_t n = x.hits + x.misses + y.hits;
    if (!n) return;
    std::fprintf(stderr, "hy41 %s: card1=%.3f hits=%.3f H2D_MB=%.3f copies=%zu\n", phase, double(y.hits) / n,
                 double(x.hits + y.hits) / n, x.bytes / 1e6, x.copies);
    x.hits = x.misses = y.hits = x.bytes = x.copies = 0;
    iq_print_profile();
}
void iq_print_profile() {
    if (predicted_copies) {
        std::fprintf(stderr, "early copies=%zu useful=%zu wasted=%zu\n", predicted_copies, predicted_used, predicted_copies - predicted_used);
        predicted_copies = predicted_used = 0;
    }
    if (!iq_times || !iq_times->windows) return;
    auto& q = *iq_times;
    std::fprintf(stderr, "card0 single windows=%d H2D_stream_ms/window=%.3f exposed_wait_ms/window=%.3f\n",
                 q.windows, q.dma / q.windows, q.wait / q.windows);
    q.windows = 0, q.dma = q.wait = 0;
}

void iq_dense(Card& C, const q4e::GgufMin& file, const iq::Dense& model, const q4e::GgufMin* draft_file) {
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
    if (!draft_file) return;
    static_assert(DL == 5 && DK == TW - 1 && LCR == 128 && LCF == N && DFFC * NC == 9216);
    const iq::Draft v(*draft_file, C.c);
    Dr& D = D_[C.c];
    for (int i = 0; i < DL; ++i) {
        const auto& t = v.layer[i];
        auto& d = D.L[i];
        auto& l = d.l;
        d.in = vec(t.an), d.pn = vec(t.pn), d.mn = vec(t.fn);
        l.qa = mat(t.qa), l.kva = mat(t.kva), l.qn = vec(t.qn), l.cn = vec(t.cn), l.sink = vec(t.sink);
        l.qb = mat(t.qb), l.gate = mat(t.gate), l.o = mat(t.o), l.kb = mat(t.kb), l.vb = mat(t.vb);
        d.fg = mat(t.fg), d.fu = mat(t.up), d.fd = mat(t.down);
        // kv_place binds the corresponding sparse plane once its arena exists.
    }
    D.eh = mat(v.eh), D.en = vec(v.en), D.hn = vec(v.hn), D.head = C.head, D.fn = vec(v.norm);
    std::vector<float> gates(3 * N);
    for (int i = 0; i < 3; ++i) iq::row(*v.gates[i].t, 0, gates.data() + i * N);
    D.gates = C.up(gates.data(), gates.size());
    D.lhn = vec(v.lhn), D.len = vec(v.len), D.cw = vec(v.confidence);
    D.corr_gate = mat(v.lg), D.corr_up = mat(v.lu), D.ld = mat(v.ld), D.corr_out = mat(v.out);
    iq::row(*v.scale.t, 0, D.scale), iq::row(*v.bias.t, 0, &D.cb);
    auto f = [&](size_t n) { return (float*) C.dalloc(n * 4); };
    D.cat = f(3 * N), D.x = f(DK * N), D.lgt = f(size_t(DK) * NVC), D.low = f(LCF + LCR), D.tok = (int*) f(1);
    D.out = hmap<int>(DK), D.conf = hmap<float>(DK);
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
    if (!C.c && iq_guess) predicted_bytes = (uint8_t*) C.dalloc(largest);
    const int np = chunk_max * TK, nt = NE + np / Batch;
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
    const size_t bytes = chunk_place(C, chunk_max, nullptr, 0);
    auto* base = (uint8_t*) C.dalloc(bytes);
    CK(cudaMemset(base, 0, bytes));
    chunk_place(C, chunk_max, base, 0);
    size_t free, total;
    CK(cudaMemGetInfo(&free, &total));
    std::fprintf(stderr, "card %d: allocations %.3f GiB, %.0f MiB free\n", C.c, C.vram / 1073741824., free / 1048576.);
}

void iq_load(const std::string& hot, const std::string& draft_path = {}) {
    const double start = now_s();
    if (a.ctx < 2048 || a.ctx > 65536 || a.ctx % 2048 || a.chunk < 0 || a.chunk > iq::MaxChunk || a.slots < 1 || a.slots > NE / 2)
        throw std::runtime_error("hy41: context 2048..65536 in steps of 2048, chunk 0..4096 and slots 1..256 required");
    if (iq_batch < 0 || iq_batch > iq::Stage || (iq_warps != 2 && iq_warps != 4 && iq_warps != 8))
        throw std::runtime_error("hy41: HY41_IQ_BATCH must be 0..32 and HY41_IQ_WARPS 2, 4 or 8");
    iq::Counts prior;
    if (!hot.empty()) {
        std::ifstream in(hot);
        prior.read(in);
    }
    for (int il = 1; il < lim; ++il) iq_layout.emplace_back(prior[il], a.slots);
    std::unique_ptr<q4e::GgufMin> df;
    drafts = !draft_path.empty();
    if (drafts) df.reset(new q4e::GgufMin(draft_path));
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
    std::fprintf(stderr, "pinned weights %.3f GiB; %d fixed experts per layer (%s), chunk %d, DFly %d, batch %d, warps %d\n",
                 pinned / 1073741824., a.slots, hot.empty() ? "ID order" : "by frequency", a.chunk, drafts, iq_batch, iq_warps);
    if (meminfo("MemAvailable:") < pinned / 1e9 + 4.) throw std::runtime_error("hy41: insufficient available RAM with 4 GB reserve");
    for (int c = 0; c < NC; ++c) {
        Card& C = K[c];
        C.dev = C.c = c, C.L.resize(NL);
        CK(cudaSetDevice(c));
        CK(cudaStreamCreate(&C.s)), CK(cudaStreamCreate(&C.cp));
        iq_dense(C, file, dense, df.get());
        buffers(C);
    }
    inboxes();
    df.reset();
    chunk_host(std::max(a.chunk, TW));
    lent = chunk_max; // separate chunk arena; neither the KV nor the cache lends slots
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
    if (iq_profile) {
        iq_times.reset(new iq::Profile);
        for (auto& layer : iq_times->transfers) for (auto& t : layer)
            for (auto* e : {&t.before, &t.after, &t.wait, &t.resume}) CK(cudaEventCreate(e));
    }
    hemb = hmap<float>(TW * N), hrow = hmap<float>(NPLE * TW * EW), hpos = hmap<int>(TW), hef = hmap<unsigned>(NPLE * 16);
    auto* embedding = pin(dense.embedding.t->nbytes);
    std::memcpy(embedding, dense.embedding.t->data, dense.embedding.t->nbytes);
    emb = embedding;
    if (drafts) danchor = hmap<int>(1), pemb = (uint16_t*) embedding;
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
            const auto& layout = iq_layout[il - 1];
            for (int id = 0; id < NE; ++id) {
                const int slot = layout.fixed[id];
                if (slot >= 0) CK(cudaMemcpy(iq_device[1].layer[il].base + slot * L.stride + off, m.data + id * n, n, cudaMemcpyHostToDevice));
                else std::memcpy(L.host + layout.host[id] * L.stride + off, m.data + id * n, n);
            }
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
    const auto& layout = iq_layout[il - 1];
    p.make(sel, first, T, layout, C.c ? nullptr : &iq_cache[il - 1]);
    if (!C.c && iq_counts) for (int k = first * TK; k < T * TK; ++k) ++(*iq_counts)[il][sel[k]];
    const size_t begin = size_t(first) * TK * LAT;
    CK(cudaMemsetAsync(D.y + begin, 0, size_t(T - first) * TK * LAT * 4, C.s));
    if (!p.picks.empty()) {
        const size_t bytes = p.picks.size() * sizeof(int);
        std::memcpy(D.hpicks, p.picks.data(), bytes);
        CK(cudaMemcpyAsync(D.picks, D.hpicks, bytes, cudaMemcpyHostToDevice, C.s));
    }
    const Work arg{D.grid, D.picks, x, xs, w, D.hidden, D.y, int(L.down_offset)};
    const bool pipeline = T <= TW && iq_batch > 0;
    const int batch = pipeline ? iq_batch : Stage;
    Profile* q = !C.c && T == 1 ? iq_times.get() : nullptr;
    if (q) q->used[il] = 0;
    auto run = [&](int start, int n) {
        iq::products(D.tiles + start, n, arg, L.gate, L.down, T <= TW, C.s, iq_warps);
    };
    int nt = 0, ring = 0, hits = 0;
    for (size_t k = 0; k < p.jobs.size();) {
        const int start = nt;
        const bool fetch = p.jobs[k].fetch;
        if (fetch) wait_on(C.cp, D.done[ring]);
        Transfer* timing = q && fetch ? &q->transfers[il][q->used[il]++] : nullptr;
        if (timing) CK(cudaEventRecord(timing->before, C.cp));
        int n = 0;
        do {
            const auto& j = p.jobs[k++];
            uint8_t* dest = j.slot < 0 ? D.stage[ring] + n * L.stride : L.base + j.slot * L.stride;
            if (fetch) {
                // The same stream owns the early fill, any promotion and the next
                // prediction. Keep the planned destination and ready event unchanged.
                if (j.id == predicted_id) {
                    CK(cudaMemcpyAsync(dest, predicted_bytes, L.stride, cudaMemcpyDeviceToDevice, C.cp));
                    ++predicted_used;
                } else {
                    CK(cudaMemcpyAsync(dest, L.host + layout.host[j.id] * L.stride, L.stride, cudaMemcpyHostToDevice, C.cp));
                    D.bytes += L.stride, ++D.copies;
                }
                D.misses += j.n;
            } else D.hits += j.n;
            for (int b = 0; b < j.n; b += Batch) D.htiles[nt++] = {dest, j.first + b, std::min(Batch, j.n - b)};
            ++n;
        } while (k < p.jobs.size() && p.jobs[k].fetch == fetch && (!fetch || n < batch));
        if (timing) CK(cudaEventRecord(timing->after, C.cp));
        // Descriptors for hits are already on the compute stream. Launch them after
        // starting the first fill, before queuing another H2D on the same copy engine.
        if (hits) run(0, hits), hits = 0;
        if (fetch && pipeline) CK(cudaEventRecord(D.ready[ring], C.cp));
        if (timing) CK(cudaEventRecord(timing->wait, C.s));
        CK(cudaMemcpyAsync(D.tiles + start, D.htiles + start, (nt - start) * sizeof(Tile), cudaMemcpyHostToDevice, C.s));
        if (!fetch && pipeline && k < p.jobs.size()) { hits = nt; continue; }
        if (fetch) {
            if (!pipeline) CK(cudaEventRecord(D.ready[ring], C.cp));
            wait_on(C.s, D.ready[ring]);
        }
        if (timing) CK(cudaEventRecord(timing->resume, C.s));
        run(start, nt - start);
        if (fetch) CK(cudaEventRecord(D.done[ring], C.s)), ring ^= 1;
    }
    if (!C.c) predicted_id = -1;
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
