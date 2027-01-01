// Greedy benchmark, not a server. Use native count-prefixed int32 token files.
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
int main(int argc, char** argv) try {
    Args a;
    a.slots = 88, a.chunk = iq::MaxChunk, a.ctx = 32768;
    int reps = 1, score = 0;
    std::string dump;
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
        else throw std::runtime_error("unknown argument " + k);
    }
    if (a.model.empty() || a.engram.empty() || a.tokens.empty() || !reps || a.ctx < 2048 || a.ctx > 65536 || a.ctx % 2048 ||
        a.chunk > iq::MaxChunk || a.slots < 1 || a.slots > NE / 2 || (score && (a.gen || dump.empty())) || score > 256 || (!dump.empty() && reps != 1))
        throw std::runtime_error("hy41-iq --model MAIN --engram TABLE --tokens FILE [--n N] [--ctx 2048..65536, multiple of 2048] [--slots S] [--chunk 0..2048] [--gen N] [--reps N | --logits NEW_FILE [--score 1..256]]");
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
    runner = new Engine(a);
    g_release = [] { runner->release(); };
    Engine& e = *runner;
    e.iq_load();
    auto window = [&](int p) {
        int next;
        e.window(ids + p, 1, p, ids + p - 2, &next);
        return next;
    };
    for (int rep = 0; rep < reps; ++rep) {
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
            std::printf("ids");
            for (int i = a.n; i < a.n + a.gen; ++i) std::printf(" %d", ids[i]);
            std::putchar('\n');
        }
        std::fflush(stdout);
    }
    if (out.is_open()) out.close();
    quit_with(0);
} catch (const std::exception& e) {
    std::fprintf(stderr, "hy41-iq: %s\n", e.what());
    quit_with(1);
}
