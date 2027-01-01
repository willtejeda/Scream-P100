// GGUF worker (--serve) or greedy benchmark with count-prefixed int32 token files.
// --gen counts timed single-token forwards after the prompt, including past EOS.
// --logits writes NV float32s after the prompt (one row per scored token with --score).
static Engine* runner = nullptr;
static int number(const char* s) {
    size_t end;
    const int n = std::stoi(s, &end);
    if (n < 0 || s[end]) throw std::runtime_error("expected a nonnegative integer");
    return n;
}
static void stats(Engine& e, const char* phase, int n, double sec) {
    auto& a = e.iq_device[0];
    auto& b = e.iq_device[1];
    const size_t picks = a.hits + b.hits + a.misses;
    std::printf("%s tokens=%d seconds=%.6f tok_s=%.3f picks=%zu card1=%zu hits=%.3f copies=%zu H2D_MB=%.3f\n",
                phase, n, sec, n / sec, picks, b.hits, double(a.hits + b.hits) / picks, a.copies, a.bytes / 1e6);
    a.hits = a.misses = a.bytes = a.copies = b.hits = 0;
    e.iq_print_profile();
}
static void logits(Engine& e, std::ofstream& out, int next) {
    std::vector<float> values(NV);
    for (auto& c : e.K) {
        CK(cudaSetDevice(c.dev));
        CK(cudaMemcpy(values.data() + c.c * NVC, c.lg, NVC * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaSetDevice(0));
    for (const float v : values) if (!std::isfinite(v)) throw std::runtime_error("nonfinite logits");
    if (values[next] != *std::max_element(values.begin(), values.end())) throw std::runtime_error("argmax mismatch");
    out.write((const char*) values.data(), NV * 4);
}
static Engine& load(const Args& a, const std::string& hot, const std::string& draft = {}) {
    runner = new Engine(a);
    g_release = [] { runner->release(); };
    runner->iq_load(hot, draft);
    return *runner;
}
static void serve_iq(int argc, char** argv) {
    const auto s = q4e::parse_serve_args(argc, argv);
    const char* table = std::getenv("HY41_ENGRAM");
    const char* hot = std::getenv("HY41_IQ_HOT");
    if (!table || !*table || s.batch != 1 || s.vision || (s.spec > 0 && s.mtp.empty()))
        throw std::runtime_error("hy41-iq needs HY41_ENGRAM, one text slot and --mtp DFLY when --spec is enabled");
    Args a;
    a.model = s.model, a.engram = table, a.ctx = s.max_ctx, a.chunk = env_i("HY41_CHUNK", 2048);
    // Reserve space for the unpacked drafter, longer KV planes and larger chunk scratch.
    a.slots = env_i("HY41_SLOTS", 88 - (s.spec ? 10 : 0) - (a.ctx > 32768 ? 7 : 0) - (a.chunk > 2048 ? 8 : 0));
    Engine& e = load(a, hot ? hot : "", s.spec ? s.mtp : "");
    Serve engine(e, s.spec, s.lookup);
    engine.eos = {120025};
    // Use the kernel's process teardown on TERM, including during load. No signal
    // handler can safely free host pages while other threads are submitting CUDA work.
    quit_with(q4e::serve(engine, s));
}
int main(int argc, char** argv) try {
    if (q4e::wants_serve(argc, argv)) { serve_iq(argc, argv); return 0; }
    Args a;
    a.slots = 88, a.chunk = 2048, a.ctx = 32768;
    int reps = 1, score = 0, sweep = 0;
    std::string dump, hot, counts;
    for (int i = 1; i < argc; i += 2) {
        const std::string k = argv[i];
        if (i + 1 >= argc) throw std::runtime_error("expected a value for " + k);
        const char* v = argv[i + 1];
        if (k == "--model") a.model = v;
        else if (k == "--engram") a.engram = v;
        else if (k == "--tokens") a.tokens = v;
        else if (k == "--ctx") a.ctx = number(v);
        else if (k == "--chunk") a.chunk = number(v);
        else if (k == "--slots") a.slots = number(v);
        else if (k == "--n") a.n = number(v);
        else if (k == "--gen") a.gen = number(v);
        else if (k == "--reps") reps = number(v);
        else if (k == "--logits") dump = v;
        else if (k == "--score") score = number(v);
        else if (k == "--counts") counts = v;
        else if (k == "--hot") hot = v;
        else if (k == "--sweep") sweep = number(v);
        else throw std::runtime_error("unknown argument " + k);
    }
    if (a.model.empty() || a.engram.empty() || a.tokens.empty() || !reps || a.ctx < 2048 || a.ctx > 65536 || a.ctx % 2048 ||
        a.chunk > iq::MaxChunk || a.slots < 1 || a.slots > NE / 2 || (score && (a.gen || dump.empty())) || score > 256 || (!dump.empty() && reps != 1) ||
        sweep > 3 || (sweep && (!dump.empty() || !counts.empty())) || ((sweep == 1 || sweep == 3) && !a.gen) || (sweep == 2 && a.chunk != 4096))
        throw std::runtime_error("hy41-iq --model MAIN --engram TABLE --tokens FILE [--n N] [--ctx 2048..65536, multiple of 2048] [--slots S] [--chunk 0..4096] [--gen N] [--reps N | --logits NEW_FILE [--score 1..256]] [--counts OUT] [--hot IN] [--sweep 1=batches, 2=chunks or 3=prediction]");
    std::ifstream f(a.tokens, std::ios::binary);
    int32_t count;
    if (!f.read((char*) &count, 4) || count < 1) throw std::runtime_error("expected a count and token IDs");
    if (!a.n) a.n = count - score;
    if (a.n < 1 || a.n > count - score || a.n > a.ctx - a.gen || a.n > a.ctx - score)
        throw std::runtime_error("prompt, generation or scoring outside the input or context");
    std::vector<int> v(2 + a.n + a.gen + score, -1);
    int* ids = v.data() + 2;
    if (!f.read((char*) ids, (a.n + score) * 4)) throw std::runtime_error("short token file");
    for (int i = 0; i < a.n + score; ++i) if (unsigned(ids[i]) >= NV) throw std::runtime_error("invalid token ID");
    std::ofstream out;
    if (!dump.empty()) {
        const int fd = ::open(dump.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (fd < 0) throw std::runtime_error("expected a new logit file");
        ::close(fd);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(dump, std::ios::binary);
    }
    std::ofstream count_file;
    if (!counts.empty()) {
        const int fd = ::open(counts.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
        if (fd < 0) throw std::runtime_error("expected a new counts file");
        ::close(fd);
        count_file.exceptions(std::ios::failbit | std::ios::badbit);
        count_file.open(counts);
    }
    if (sweep == 3 && !env_i("HY41_IQ_GUESS", 0)) throw std::runtime_error("--sweep 3 needs HY41_IQ_GUESS=1");
    Engine& e = load(a, hot);
    if (!counts.empty()) e.iq_counts.reset(new iq::Counts);
    auto window = [&](int p) {
        int next;
        e.window(ids + p, 1, p, ids + p - 2, &next);
        return next;
    };
    std::vector<int> baseline;
    const std::vector<int> cases = sweep == 1 ? std::vector<int>{0, 1, 2, 4, 0} :
                                   sweep == 2 ? std::vector<int>{2048, 4096, 2048} :
                                   sweep == 3 ? std::vector<int>{0, 1, 0} : std::vector<int>{e.iq_batch};
    for (int opt : cases) for (int rep = 0; rep < reps; ++rep) {
        if (sweep == 2) a.chunk = opt;
        else if (sweep == 3) e.iq_guess = opt;
        else e.iq_batch = opt;
        std::printf("chunk=%d batch=%d warps=%d guess=%d rep=%d\n", a.chunk, e.iq_batch, e.iq_warps, e.iq_guess, rep);
        int next = -1;
        const double t0 = now_s();
        for (int p = 0; p < a.n;) {
            const int n = a.chunk ? std::min(a.chunk, a.n - p) : 1;
            next = a.chunk ? e.chunk(ids + p, n, p, ids + p + n, a.n - p - n) : window(p);
            p += n;
        }
        stats(e, "read", a.n, now_s() - t0);
        std::printf("next=%d\n", next);
        if (!dump.empty()) logits(e, out, next);
        for (int j = 1; j < score; ++j) logits(e, out, window(a.n + j - 1));
        const double t1 = now_s();
        for (int j = 0; j < a.gen; ++j) {
            ids[a.n + j] = next;
            next = window(a.n + j);
        }
        if (a.gen) {
            stats(e, "write", a.gen, now_s() - t1);
            if (sweep == 1 || sweep == 3) {
                if (baseline.empty()) baseline.assign(ids + a.n, ids + a.n + a.gen);
                else if (!std::equal(baseline.begin(), baseline.end(), ids + a.n))
                    throw std::runtime_error("greedy IDs changed during the transfer sweep");
            }
            std::printf("ids");
            for (int i = a.n; i < a.n + a.gen; ++i) std::printf(" %d", ids[i]);
            std::putchar('\n');
        }
        std::fflush(stdout);
    }
    if (out.is_open()) out.close();
    if (e.iq_counts) {
        e.iq_counts->write(count_file);
        count_file.close();
    }
    quit_with(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "hy41-iq: %s\n", e.what());
    quit_with(1);
}
