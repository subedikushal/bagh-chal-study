// Bagh-Chal rules engine + alpha-beta, mirroring training/baghchal/rules.py exactly.
//
// Cells are row*5+col. occ[]: 0 empty, 1 tiger, 2 goat. side: 0 goat to move, 1 tiger.
// Action ids follow baghchal-action: place = cell; move/capture = 25 + from*25 + to.
// Status codes: 0 playing, 1 tigers-win, 2 goats-win, 3 draw (side to move has no legal move).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int N = 25;
constexpr int WIN = 100000;
int adj[N][8], nadj[N];
bool inited = false;

struct State {
  int8_t occ[N];
  int side, placed, captured;
};

inline bool adjacent(int r1, int c1, int r2, int c2) {
  int dr = std::abs(r1 - r2), dc = std::abs(c1 - c2);
  if (dr + dc == 1) return true;
  if (dr == 1 && dc == 1) return ((r1 + c1) % 2) == 0;
  return false;
}

void init() {
  if (inited) return;
  for (int r = 0; r < 5; r++)
    for (int c = 0; c < 5; c++) {
      int i = r * 5 + c, n = 0;
      for (int dr = -1; dr <= 1; dr++)
        for (int dc = -1; dc <= 1; dc++) {
          if (!dr && !dc) continue;
          int nr = r + dr, nc = c + dc;
          if (nr < 0 || nr > 4 || nc < 0 || nc > 4) continue;
          if (adjacent(r, c, nr, nc)) adj[i][n++] = nr * 5 + nc;
        }
      nadj[i] = n;
    }
  inited = true;
}

// Landing cell of a tiger at `from` jumping over the neighbour `mid`, or -1.
inline int landing(int from, int mid) {
  int fr = from / 5, fc = from % 5, mr = mid / 5, mc = mid % 5;
  int tr = 2 * mr - fr, tc = 2 * mc - fc;
  if (tr < 0 || tr > 4 || tc < 0 || tc > 4) return -1;
  return tr * 5 + tc;
}

int legal(const State& s, int32_t* out) {
  int n = 0;
  if (s.side == 0) {
    if (s.placed < 20) {
      for (int i = 0; i < N; i++)
        if (s.occ[i] == 0) out[n++] = i;
    } else {
      for (int f = 0; f < N; f++)
        if (s.occ[f] == 2)
          for (int k = 0; k < nadj[f]; k++)
            if (s.occ[adj[f][k]] == 0) out[n++] = N + f * N + adj[f][k];
    }
  } else {
    for (int f = 0; f < N; f++) {
      if (s.occ[f] != 1) continue;
      for (int k = 0; k < nadj[f]; k++) {
        int m = adj[f][k];
        if (s.occ[m] == 0) out[n++] = N + f * N + m;
        else if (s.occ[m] == 2) {
          int t = landing(f, m);
          if (t >= 0 && s.occ[t] == 0) out[n++] = N + f * N + t;
        }
      }
    }
  }
  std::sort(out, out + n);
  return n;
}

inline void apply(State& s, int a) {
  if (a < N) {
    s.occ[a] = 2;
    s.placed++;
  } else {
    int from = (a - N) / N, to = (a - N) % N;
    int fr = from / 5, fc = from % 5, tr = to / 5, tc = to % 5;
    s.occ[to] = s.occ[from];
    s.occ[from] = 0;
    if (std::abs(tr - fr) == 2 || std::abs(tc - fc) == 2) {
      s.occ[((fr + tr) / 2) * 5 + (fc + tc) / 2] = 0;
      s.captured++;
    }
  }
  s.side ^= 1;
}

bool all_tigers_trapped(const State& s) {
  for (int f = 0; f < N; f++) {
    if (s.occ[f] != 1) continue;
    for (int k = 0; k < nadj[f]; k++) {
      int m = adj[f][k];
      if (s.occ[m] == 0) return false;
      if (s.occ[m] == 2) {
        int t = landing(f, m);
        if (t >= 0 && s.occ[t] == 0) return false;
      }
    }
  }
  return true;
}

int status(const State& s) {
  if (s.captured >= 5) return 1;
  if (all_tigers_trapped(s)) return 2;
  int32_t tmp[700];
  if (legal(s, tmp) == 0) return 3;
  return 0;
}

// Static evaluation from the tiger's point of view.
int eval_tiger(const State& s) {
  int mobility = 0, trapped = 0;
  bool hit[N] = {false};
  int hanging = 0;
  for (int f = 0; f < N; f++) {
    if (s.occ[f] != 1) continue;
    int m = 0;
    for (int k = 0; k < nadj[f]; k++) {
      int nb = adj[f][k];
      if (s.occ[nb] == 0) m++;
      else if (s.occ[nb] == 2) {
        int t = landing(f, nb);
        if (t >= 0 && s.occ[t] == 0) {
          m++;
          if (!hit[nb]) { hit[nb] = true; hanging++; }
        }
      }
    }
    mobility += m;
    if (m == 0) trapped++;
  }
  return 120 * s.captured + 4 * mobility - 60 * trapped + 25 * hanging;
}

struct Rng {
  uint64_t x;
  explicit Rng(uint64_t seed) : x(seed * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL) {}
  uint64_t next() {
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    return x * 0x2545F4914F6CDD1DULL;
  }
};

uint64_t g_nodes = 0;

int negamax(const State& s, int depth, int alpha, int beta, int ply) {
  g_nodes++;
  int st = status(s);
  if (st == 1 || st == 2) return -(WIN - ply);   // the side to move is the loser
  if (st == 3) return 0;
  if (depth == 0) {
    int e = eval_tiger(s);
    return s.side == 1 ? e : -e;
  }
  int32_t moves[700];
  int n = legal(s, moves);
  // captures first for the tiger (cheap, effective ordering)
  if (s.side == 1) {
    int32_t* mid = std::stable_partition(moves, moves + n, [](int a) {
      if (a < N) return false;
      int from = (a - N) / N, to = (a - N) % N;
      return std::abs(from / 5 - to / 5) == 2 || std::abs(from % 5 - to % 5) == 2;
    });
    (void)mid;
  }
  int best = -WIN * 2;
  for (int i = 0; i < n; i++) {
    State c = s;
    apply(c, moves[i]);
    int v = -negamax(c, depth - 1, -beta, -alpha, ply + 1);
    if (v > best) best = v;
    if (best > alpha) alpha = best;
    if (alpha >= beta) break;
  }
  return best;
}

State make_state(const int8_t* occ, int side, int placed, int captured) {
  State s;
  std::memcpy(s.occ, occ, N);
  s.side = side; s.placed = placed; s.captured = captured;
  return s;
}

}  // namespace

extern "C" {

int bc_legal(const int8_t* occ, int side, int placed, int captured, int32_t* out) {
  init();
  return legal(make_state(occ, side, placed, captured), out);
}

// Applies `action`; writes the new occupancy and {side, placed, captured}; returns the status code.
int bc_apply(const int8_t* occ, int side, int placed, int captured, int action, int8_t* occ_out, int32_t* meta_out) {
  init();
  State s = make_state(occ, side, placed, captured);
  apply(s, action);
  std::memcpy(occ_out, s.occ, N);
  meta_out[0] = s.side; meta_out[1] = s.placed; meta_out[2] = s.captured;
  return status(s);
}

// Fixed-depth alpha-beta (depth in plies). Ties between equally good root moves are broken
// uniformly at random from `seed`. Returns the chosen action id, or -1 if there is none.
int bc_alphabeta(const int8_t* occ, int side, int placed, int captured, int depth, uint64_t seed,
                 double* score_out, uint64_t* nodes_out) {
  init();
  State s = make_state(occ, side, placed, captured);
  int32_t moves[700];
  int n = legal(s, moves);
  if (n == 0) return -1;
  Rng rng(seed);
  for (int i = n - 1; i > 0; i--) std::swap(moves[i], moves[rng.next() % (uint64_t)(i + 1)]);
  g_nodes = 0;
  int best = -WIN * 4, pick = moves[0], ties = 0;
  for (int i = 0; i < n; i++) {
    State c = s;
    apply(c, moves[i]);
    int v = -negamax(c, depth - 1, -WIN * 4, -(best - 1), 1);
    if (v > best) { best = v; pick = moves[i]; ties = 1; }
    else if (v == best) { ties++; if (rng.next() % (uint64_t)ties == 0) pick = moves[i]; }
  }
  if (score_out) *score_out = best;
  if (nodes_out) *nodes_out = g_nodes;
  return pick;
}

}  // extern "C"
