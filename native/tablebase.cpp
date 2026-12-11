// Exact movement-phase tablebase for Bagh-Chal (retrograde analysis).
//
// Positions: all 20 goats placed, c in 0..4 goats captured (so 20-c goats on the board),
// 4 tigers, side to move. 12650 tiger sets x (21 + 210 + 1330 + 5985 + 20349) goat sets x 2
// sides = 7.06e8 positions. Values are game-theoretic with infinite play: a position is a WIN
// or LOSS for the side to move only if that side can force it; everything else is a DRAW
// (this includes the goat-stall draw of the rules engine and unresolved cycles).
//
// Rules mirror training/baghchal/rules.py:
//   capture #5 -> tigers win; else all tigers immobile -> goats win; else the side to move has
//   no legal move -> draw. Tigers step to adjacent empty points or jump a goat to an empty point;
//   goats step to adjacent empty points (movement phase).
//
// Storage: res[state] (uint16): 0 = draw/unresolved, else (dtm << 1) | is_loss, where dtm is the
// number of plies to the end of the game under optimal play (win: shortest, loss: longest).
// Algorithm: counter-based retrograde BFS (dtm order). `--verify` re-derives every value from the
// game rules with an independent forward pass and reports any violation.
//
// Build: g++ -O3 -march=native -std=c++17 -fopenmp -DTB_MAIN -o tb_build tablebase.cpp
//        g++ -O3 -march=native -std=c++17 -shared -fPIC -o libtablebase.so tablebase.cpp
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_thread_num() { return 0; }
#endif
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int N = 25;
constexpr uint32_t FULL = (1u << N) - 1;
constexpr int NLAYER = 5;                       // c = 0..4 captured
uint32_t nbr[N];
int nbrs[N][8], nn[N];
struct Jump { int mid, to; };
Jump jmp[N][8];
int njmp[N];
uint64_t binom[32][32];
uint64_t CG[NLAYER];                            // goat-set count per layer (C(21, 20-c))
uint64_t layerOff[NLAYER + 1];                  // in units of (tiger-set x goat-set), before *2 sides
constexpr uint64_t NT = 12650;                  // C(25,4)
uint64_t TOTAL = 0;

inline bool adjacent(int r1, int c1, int r2, int c2) {
  int dr = abs(r1 - r2), dc = abs(c1 - c2);
  if (dr + dc == 1) return true;
  if (dr == 1 && dc == 1) return ((r1 + c1) % 2) == 0;
  return false;
}

void init_tables() {
  static bool done = false;
  if (done) return;
  for (int n = 0; n < 32; n++) {
    binom[n][0] = 1;
    for (int k = 1; k < 32; k++) binom[n][k] = (n == 0) ? 0 : binom[n - 1][k - 1] + binom[n - 1][k];
  }
  for (int r = 0; r < 5; r++)
    for (int c = 0; c < 5; c++) {
      int i = r * 5 + c;
      nn[i] = 0; njmp[i] = 0; nbr[i] = 0;
      for (int dr = -1; dr <= 1; dr++)
        for (int dc = -1; dc <= 1; dc++) {
          if (!dr && !dc) continue;
          int nr = r + dr, nc = c + dc;
          if (nr < 0 || nr > 4 || nc < 0 || nc > 4) continue;
          if (!adjacent(r, c, nr, nc)) continue;
          int m = nr * 5 + nc;
          nbrs[i][nn[i]++] = m;
          nbr[i] |= 1u << m;
          int tr = r + 2 * dr, tc = c + 2 * dc;
          if (tr >= 0 && tr < 5 && tc >= 0 && tc < 5) jmp[i][njmp[i]++] = {m, tr * 5 + tc};
        }
    }
  uint64_t off = 0;
  for (int c = 0; c < NLAYER; c++) {
    CG[c] = binom[21][20 - c];
    layerOff[c] = off;
    off += NT * CG[c];
  }
  layerOff[NLAYER] = off;
  TOTAL = off * 2;
  done = true;
}

// ---- ranking (colex combinatorial number system) --------------------------------------------
inline uint64_t rank_mask(uint32_t m) {
  uint64_t r = 0;
  int i = 1;
  while (m) {
    int p = __builtin_ctz(m);
    m &= m - 1;
    r += binom[p][i++];
  }
  return r;
}
inline uint32_t unrank(uint64_t r, int k) {
  uint32_t m = 0;
  for (int i = k; i >= 1; i--) {
    int p = i - 1;
    while (binom[p + 1][i] <= r) p++;
    r -= binom[p][i];
    m |= 1u << p;
  }
  return m;
}

inline uint64_t encode(uint32_t t, uint32_t g, int side) {
  int c = 20 - __builtin_popcount(g);
  uint32_t gfree = _pext_u32(g, ~t & FULL);
  uint64_t idx = layerOff[c] + rank_mask(t) * CG[c] + rank_mask(gfree);
  return idx * 2 + side;
}
inline void decode(uint64_t s, uint32_t& t, uint32_t& g, int& side, int& c) {
  side = (int)(s & 1);
  uint64_t x = s >> 1;
  c = 0;
  while (x >= layerOff[c + 1]) c++;
  x -= layerOff[c];
  uint64_t rt = x / CG[c], rg = x % CG[c];
  t = unrank(rt, 4);
  uint32_t gfree = unrank(rg, 20 - c);
  g = _pdep_u32(gfree, ~t & FULL);
}

// ---- rules -----------------------------------------------------------------------------------
inline bool trapped(uint32_t t, uint32_t g) {
  uint32_t occ = t | g;
  uint32_t tt = t;
  while (tt) {
    int f = __builtin_ctz(tt);
    tt &= tt - 1;
    if (nbr[f] & ~occ & FULL) return false;
    for (int k = 0; k < njmp[f]; k++)
      if (((g >> jmp[f][k].mid) & 1) && !((occ >> jmp[f][k].to) & 1)) return false;
  }
  return true;
}
inline bool goat_has_move(uint32_t t, uint32_t g) {
  uint32_t occ = t | g, gg = g;
  while (gg) {
    int f = __builtin_ctz(gg);
    gg &= gg - 1;
    if (nbr[f] & ~occ & FULL) return true;
  }
  return false;
}

enum Kind : uint8_t { NTERM = 0, TWIN = 1, TLOSS = 2, TDRAW = 3 };
struct Child { uint32_t t, g; uint8_t side, kind; };

// Classify the position reached after the mover played (t2, g2), given `captured2` total captures.
inline Kind classify(int mover_side, uint32_t t2, uint32_t g2, int captured2) {
  if (captured2 >= 5) return TWIN;                                   // only a tiger can capture
  if (trapped(t2, g2)) return mover_side == 0 ? TWIN : TLOSS;        // goats-win
  if (mover_side == 1 && !goat_has_move(t2, g2)) return TDRAW;       // goat stall after a tiger move
  return NTERM;
}

int children(uint32_t t, uint32_t g, int side, int c, Child* out) {
  int n = 0;
  uint32_t occ = t | g;
  if (side == 1) {
    uint32_t tt = t;
    while (tt) {
      int f = __builtin_ctz(tt);
      tt &= tt - 1;
      uint32_t steps = nbr[f] & ~occ & FULL;
      while (steps) {
        int m = __builtin_ctz(steps);
        steps &= steps - 1;
        uint32_t t2 = (t ^ (1u << f)) | (1u << m);
        out[n++] = {t2, g, 0, (uint8_t)classify(1, t2, g, c)};
      }
      for (int k = 0; k < njmp[f]; k++) {
        int mid = jmp[f][k].mid, to = jmp[f][k].to;
        if (((g >> mid) & 1) && !((occ >> to) & 1)) {
          uint32_t t2 = (t ^ (1u << f)) | (1u << to), g2 = g ^ (1u << mid);
          out[n++] = {t2, g2, 0, (uint8_t)classify(1, t2, g2, c + 1)};
        }
      }
    }
  } else {
    uint32_t gg = g;
    while (gg) {
      int f = __builtin_ctz(gg);
      gg &= gg - 1;
      uint32_t steps = nbr[f] & ~occ & FULL;
      while (steps) {
        int m = __builtin_ctz(steps);
        steps &= steps - 1;
        uint32_t g2 = (g ^ (1u << f)) | (1u << m);
        out[n++] = {t, g2, 1, (uint8_t)classify(0, t, g2, c)};
      }
    }
  }
  return n;
}

// Predecessors of the non-terminal position (t, g, side, c): positions p such that some legal
// move of p leads to it. Emits (t', g', side', c') for each.
struct Pred { uint32_t t, g; uint8_t side, c; };
int predecessors(uint32_t t, uint32_t g, int side, int c, Pred* out) {
  int n = 0;
  uint32_t occ = t | g;
  if (side == 0) {                       // goat to move now => a tiger just moved
    uint32_t tt = t;
    while (tt) {
      int x = __builtin_ctz(tt);
      tt &= tt - 1;
      uint32_t ys = nbr[x] & ~occ & FULL;               // un-step: tiger came from an empty neighbour
      while (ys) {
        int y = __builtin_ctz(ys);
        ys &= ys - 1;
        out[n++] = {(t ^ (1u << x)) | (1u << y), g, 1, (uint8_t)c};
      }
      if (c >= 1)                                        // un-capture: came from y over mid (both empty)
        for (int k = 0; k < njmp[x]; k++) {
          int mid = jmp[x][k].mid, y = jmp[x][k].to;     // jump list is symmetric under reversal
          if (!((occ >> mid) & 1) && !((occ >> y) & 1))
            out[n++] = {(t ^ (1u << x)) | (1u << y), g | (1u << mid), 1, (uint8_t)(c - 1)};
        }
    }
  } else {                               // tiger to move now => a goat just moved (step)
    uint32_t gg = g;
    while (gg) {
      int x = __builtin_ctz(gg);
      gg &= gg - 1;
      uint32_t ys = nbr[x] & ~occ & FULL;
      while (ys) {
        int y = __builtin_ctz(ys);
        ys &= ys - 1;
        uint32_t g2 = (g ^ (1u << x)) | (1u << y);
        if (!trapped(t, g2)) out[n++] = {t, g2, 0, (uint8_t)c};   // predecessor must not already be over
      }
    }
  }
  return n;
}

// ---- solver ----------------------------------------------------------------------------------
std::vector<uint16_t> res;
std::vector<uint8_t> pending;

inline bool valid_state(uint32_t t, uint32_t g) { return !trapped(t, g); }

void solve(int threads) {
  init_tables();
  res.assign(TOTAL, 0);
  pending.assign(TOTAL, 0);
  std::vector<uint32_t> queue;
  queue.reserve(1 << 26);
  std::vector<std::vector<uint32_t>> seeds(threads);
#pragma omp parallel num_threads(threads)
  {
    int tid = omp_get_thread_num();
    Child ch[300];
#pragma omp for schedule(dynamic, 1 << 16)
    for (int64_t s = 0; s < (int64_t)TOTAL; s++) {
      uint32_t t, g; int side, c;
      decode((uint64_t)s, t, g, side, c);
      if (!valid_state(t, g)) continue;
      int n = children(t, g, side, c, ch);
      int nt = 0, td = 0, tw = 0, tl = 0;
      for (int i = 0; i < n; i++) {
        if (ch[i].kind == NTERM) nt++;
        else if (ch[i].kind == TWIN) tw++;
        else if (ch[i].kind == TLOSS) tl++;
        else td++;
      }
      if (tw) { res[s] = (1 << 1) | 0; seeds[tid].push_back((uint32_t)s); continue; }
      pending[s] = (uint8_t)(nt + td);
      if (n > 0 && nt + td == 0) { res[s] = (1 << 1) | 1; seeds[tid].push_back((uint32_t)s); }
      (void)tl;
    }
  }
  // dtm-1 states form the initial queue (order inside a dtm level is irrelevant)
  for (auto& v : seeds) queue.insert(queue.end(), v.begin(), v.end());
  fprintf(stderr, "[tb] init done: %zu immediate results\n", queue.size());
  Pred pr[400];
  size_t head = 0;
  uint64_t wins = 0, losses = 0;
  while (head < queue.size()) {
    uint64_t s = queue[head++];
    uint16_t r = res[s];
    bool is_loss = r & 1;
    uint16_t dtm = r >> 1;
    (is_loss ? losses : wins)++;
    uint32_t t, g; int side, c;
    decode(s, t, g, side, c);
    int np = predecessors(t, g, side, c, pr);
    for (int i = 0; i < np; i++) {
      uint64_t p = encode(pr[i].t, pr[i].g, pr[i].side);
      if (res[p]) continue;
      if (is_loss) {
        res[p] = (uint16_t)(((dtm + 1) << 1) | 0);
        queue.push_back((uint32_t)p);
      } else if (--pending[p] == 0) {
        res[p] = (uint16_t)(((dtm + 1) << 1) | 1);
        queue.push_back((uint32_t)p);
      }
    }
    if ((head & ((1u << 24) - 1)) == 0) fprintf(stderr, "[tb] processed %zu / %zu (dtm %u)\n", head, queue.size(), dtm);
  }
  fprintf(stderr, "[tb] solved: %llu wins, %llu losses\n", (unsigned long long)wins, (unsigned long long)losses);
}

// Independent verification: re-derive every value from the rules with a forward pass.
int64_t verify(int threads, int64_t* stats /* [layer*6 + side*3 + {draw,win,loss}] */) {
  init_tables();
  std::atomic<int64_t> bad{0};
  std::vector<int64_t> local(threads * 30, 0);
#pragma omp parallel num_threads(threads)
  {
    int tid = omp_get_thread_num();
    Child ch[300];
#pragma omp for schedule(dynamic, 1 << 16)
    for (int64_t s = 0; s < (int64_t)TOTAL; s++) {
      uint32_t t, g; int side, c;
      decode((uint64_t)s, t, g, side, c);
      if (!valid_state(t, g)) continue;
      int n = children(t, g, side, c, ch);
      uint16_t r = res[s];
      int kind = r == 0 ? 0 : ((r & 1) ? 2 : 1);
      local[tid * 30 + c * 6 + side * 3 + kind]++;
      bool any_win = false, all_lose = n > 0, ok = true;
      int best_win = 1 << 20, worst_loss = 0;
      for (int i = 0; i < n; i++) {
        int cv;                 // value of the child for the *mover*: +1 win, -1 loss, 0 draw/unknown, dtm in cd
        int cd = 0;
        if (ch[i].kind == TWIN) { cv = 1; cd = 0; }
        else if (ch[i].kind == TLOSS) { cv = -1; cd = 0; }
        else if (ch[i].kind == TDRAW) { cv = 0; }
        else {
          int cc = 20 - __builtin_popcount(ch[i].g);
          uint16_t rr = res[encode(ch[i].t, ch[i].g, ch[i].side)];
          (void)cc;
          if (rr == 0) cv = 0;
          else if (rr & 1) { cv = 1; cd = rr >> 1; }      // child is a LOSS for its mover => WIN for us
          else { cv = -1; cd = rr >> 1; }
        }
        if (cv == 1) { any_win = true; best_win = std::min(best_win, cd + 1); }
        if (cv != -1) all_lose = false; else worst_loss = std::max(worst_loss, cd + 1);
      }
      if (kind == 1) ok = any_win && (int)(r >> 1) == best_win;
      else if (kind == 2) ok = all_lose && (int)(r >> 1) == worst_loss;
      else ok = !any_win && !all_lose;
      if (!ok) bad++;
    }
  }
  for (int i = 0; i < 30; i++) {
    int64_t sum = 0;
    for (int th = 0; th < threads; th++) sum += local[th * 30 + i];
    stats[i] = sum;
  }
  return bad;
}

}  // namespace

// ---- C API used by the Python wrapper --------------------------------------------------------
static const uint16_t* g_map = nullptr;
extern "C" {
int tb_open(const char* path) {
  init_tables();
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  void* p = mmap(nullptr, TOTAL * 2 + 64, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return -2;
  g_map = (const uint16_t*)((const char*)p + 64);
  return 0;
}
// Returns -1 for an invalid/terminal/out-of-domain position, else the stored uint16 (see header).
int tb_lookup(uint32_t tiger_mask, uint32_t goat_mask, int side) {
  if (!g_map) return -3;
  init_tables();
  int k = __builtin_popcount(goat_mask);
  if (__builtin_popcount(tiger_mask) != 4 || k < 16 || k > 20 || (tiger_mask & goat_mask)) return -1;
  if (trapped(tiger_mask, goat_mask)) return -1;
  return g_map[encode(tiger_mask, goat_mask, side)];
}
uint64_t tb_size() { init_tables(); return TOTAL; }
}

#ifdef TB_MAIN
// Self-test: index round trip, and predecessors() is the exact inverse of children().
static int selftest(int64_t samples) {
  init_tables();
  uint64_t x = 88172645463325252ULL;
  auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
  Child ch[300];
  Pred pr[400];
  Child ch2[300];
  int64_t roundtrip_bad = 0, fwd_bad = 0, back_bad = 0, edges = 0, checked = 0, stalls = 0;
  for (int64_t n = 0; n < samples; n++) {
    uint64_t s = rnd() % TOTAL;
    uint32_t t, g; int side, c;
    decode(s, t, g, side, c);
    if (encode(t, g, side) != s) roundtrip_bad++;
    if (!valid_state(t, g)) continue;
    checked++;
    // forward: every non-terminal child must list s among its predecessors
    int nc = children(t, g, side, c, ch);
    for (int i = 0; i < nc; i++) {
      if (ch[i].kind != NTERM) continue;
      int cc = 20 - __builtin_popcount(ch[i].g);
      int np = predecessors(ch[i].t, ch[i].g, ch[i].side, cc, pr);
      bool found = false;
      for (int j = 0; j < np; j++)
        if (pr[j].t == t && pr[j].g == g && pr[j].side == side && pr[j].c == c) found = true;
      if (!found) fwd_bad++;
      edges++;
    }
    // backward: every predecessor must reach s by a legal non-terminal move. A goat-stall
    // position (goat to move, no goat move) is a drawn terminal for its predecessors and is never
    // resolved, so its predecessors are never generated by the solver; skip it here.
    if (side == 0 && !goat_has_move(t, g)) { stalls++; continue; }
    int np = predecessors(t, g, side, c, pr);
    for (int j = 0; j < np; j++) {
      int n2 = children(pr[j].t, pr[j].g, pr[j].side, pr[j].c, ch2);
      bool found = false;
      for (int i = 0; i < n2; i++)
        if (ch2[i].kind == NTERM && ch2[i].t == t && ch2[i].g == g && ch2[i].side == side) found = true;
      if (!found || !valid_state(pr[j].t, pr[j].g)) back_bad++;
      edges++;
    }
  }
  printf("selftest: %lld random states (%lld valid), %lld edges; round-trip errors %lld, "
         "child-without-matching-predecessor %lld, predecessor-without-matching-move %lld (stall positions skipped: %lld)\n",
         (long long)samples, (long long)checked, (long long)edges, (long long)roundtrip_bad, (long long)fwd_bad,
         (long long)back_bad, (long long)stalls);
  return (roundtrip_bad || fwd_bad || back_bad) ? 3 : 0;
}

int main(int argc, char** argv) {
  if (argc >= 3 && !strcmp(argv[1], "--selftest")) return selftest(atoll(argv[2]));
  if (argc < 2) { fprintf(stderr, "usage: tb_build OUT.tb [--threads N] [--verify] [--verify-only]\n"); return 2; }
  int threads = 8;
  bool do_verify = false, verify_only = false;
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--verify")) do_verify = true;
    else if (!strcmp(argv[i], "--verify-only")) { do_verify = verify_only = true; }
  }
  init_tables();
  fprintf(stderr, "[tb] %llu positions\n", (unsigned long long)TOTAL);
  if (verify_only) {
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 64, SEEK_SET);
    res.resize(TOTAL);
    if (fread(res.data(), 2, TOTAL, f) != TOTAL) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
  } else {
    solve(threads);
    FILE* f = fopen(argv[1], "wb");
    char hdr[64] = {0};
    memcpy(hdr, "BCTB1", 5);
    fwrite(hdr, 1, 64, f);
    fwrite(res.data(), 2, TOTAL, f);
    fclose(f);
  }
  int64_t stats[30];
  for (int i = 0; i < 30; i++) stats[i] = 0;
  if (do_verify) {
    int64_t bad = verify(threads, stats);
    fprintf(stderr, "[tb] verification violations: %lld\n", (long long)bad);
    for (int c = 0; c < NLAYER; c++)
      for (int side = 0; side < 2; side++)
        printf("captured=%d side=%s draw=%lld win=%lld loss=%lld\n", c, side ? "tiger" : "goat",
               (long long)stats[c * 6 + side * 3], (long long)stats[c * 6 + side * 3 + 1], (long long)stats[c * 6 + side * 3 + 2]);
    return bad == 0 ? 0 : 3;
  }
  return 0;
}
#endif
