// Exact placement-phase search into the movement-phase table, and child expansion for fitting placement values.
// Builds on native/tablebase.cpp (same translation unit, so its board tables and table lookup are shared).
//   g++ -O3 -march=native -std=c++17 -shared -fPIC -o libplacement.so placement.cpp
#include "tablebase.cpp"
#include <vector>

namespace {

// Exact value of a movement-phase position for the side to move: 1 win, 0 draw, -1 loss.
inline int tb_value(uint32_t t, uint32_t g, int side) {
  uint16_t raw = g_map[encode(t, g, side)];
  if (raw == 0) return 0;
  return (raw & 1) ? -1 : 1;
}

// Negamax over win/draw/loss for the side to move in a placement-phase position (placed < 20 goats placed so far,
// c captured; side 0 goat places, 1 tiger moves). Leaves after the 20th placement come from the table.
// Transposition table kept across calls: bounds [lo, hi] on the exact value of (t, g, side, c); placed follows from
// them (placed = goats on the board + captured). Always replace.
struct TTEntry { uint64_t key; int8_t lo, hi; };
constexpr uint64_t TT_SIZE = 1ull << 22;
std::vector<TTEntry> g_tt;

inline uint64_t tt_key(uint32_t t, uint32_t g, int side, int c) {
  return (uint64_t)t | ((uint64_t)g << 25) | ((uint64_t)side << 50) | ((uint64_t)c << 51) | (1ull << 62);
}

inline uint64_t tt_slot(uint64_t key) { return (key * 0x9E3779B97F4A7C15ull) >> 42; }

int pl_search_body(uint32_t t, uint32_t g, int side, int placed, int c, int alpha, int beta, uint64_t& nodes);

int pl_search(uint32_t t, uint32_t g, int side, int placed, int c, int alpha, int beta, uint64_t& nodes) {
  if (g_tt.empty()) g_tt.assign(TT_SIZE, TTEntry{0, -1, 1});
  uint64_t key = tt_key(t, g, side, c);
  TTEntry& e = g_tt[tt_slot(key)];
  int lo = -1, hi = 1;
  if (e.key == key) {
    lo = e.lo; hi = e.hi;
    if (lo == hi || lo >= beta) return lo;
    if (hi <= alpha) return hi;
  }
  int a = alpha > lo ? alpha : lo, b = beta < hi ? beta : hi;
  int v = pl_search_body(t, g, side, placed, c, a, b, nodes);
  if (v <= a) hi = v < hi ? v : hi;
  else if (v >= b) lo = v > lo ? v : lo;
  else lo = hi = v;
  TTEntry& slot = g_tt[tt_slot(key)];
  slot.key = key; slot.lo = (int8_t)lo; slot.hi = (int8_t)hi;
  return v;
}

int pl_search_body(uint32_t t, uint32_t g, int side, int placed, int c, int alpha, int beta, uint64_t& nodes) {
  nodes++;
  int best = -2;
  if (side == 0) {
    uint32_t empty = ~(t | g) & FULL;
    while (empty) {
      int sq = __builtin_ctz(empty);
      empty &= empty - 1;
      uint32_t g2 = g | (1u << sq);
      int v;
      if (trapped(t, g2)) v = 1;
      else if (placed + 1 == 20) v = -tb_value(t, g2, 1);
      else v = -pl_search(t, g2, 1, placed + 1, c, -beta, -alpha, nodes);
      if (v > best) best = v;
      if (best > alpha) alpha = best;
      if (alpha >= beta) break;
    }
    return best;
  }
  uint32_t occ = t | g;
  // Captures first: they decide most cut-offs.
  for (int pass = 0; pass < 2; pass++) {
    uint32_t tt = t;
    while (tt) {
      int f = __builtin_ctz(tt);
      tt &= tt - 1;
      if (pass == 0) {
        for (int k = 0; k < njmp[f]; k++) {
          int mid = jmp[f][k].mid, to = jmp[f][k].to;
          if (!((g >> mid) & 1) || ((occ >> to) & 1)) continue;
          uint32_t t2 = (t ^ (1u << f)) | (1u << to), g2 = g ^ (1u << mid);
          int v;
          if (c + 1 >= 5) v = 1;
          else if (trapped(t2, g2)) v = -1;
          else v = -pl_search(t2, g2, 0, placed, c + 1, -beta, -alpha, nodes);
          if (v > best) best = v;
          if (best > alpha) alpha = best;
          if (alpha >= beta) return best;
        }
      } else {
        uint32_t steps = nbr[f] & ~occ & FULL;
        while (steps) {
          int m = __builtin_ctz(steps);
          steps &= steps - 1;
          uint32_t t2 = (t ^ (1u << f)) | (1u << m);
          int v;
          if (trapped(t2, g)) v = -1;
          else v = -pl_search(t2, g, 0, placed, c, -beta, -alpha, nodes);
          if (v > best) best = v;
          if (best > alpha) alpha = best;
          if (alpha >= beta) return best;
        }
      }
    }
  }
  return best;
}

}  // namespace

extern "C" {
// Exact value for the side to move (1, 0, -1) of a placement-phase position; *nodes receives the nodes searched.
int pl_value(uint32_t t, uint32_t g, int side, int placed, int c, uint64_t* nodes) {
  init_tables();
  uint64_t n = 0;
  int v = pl_search(t, g, side, placed, c, -1, 1, n);
  if (nodes) *nodes = n;
  return v;
}

// Goat-to-move placement position: every (placement, tiger reply) pair. For entry k, parent[k] is the index of the
// placement among the empty squares (ascending), and either final[k] = 1 with value[k] the goats' result (+1, 0, -1:
// trap, exact movement value after the 20th placement, five captures), or final[k] = 0 with (ot, og, oc) the
// goat-to-move placement position reached (placed + 1 goats placed). Returns the number of entries.
int pl_expand(uint32_t t, uint32_t g, int placed, int c, uint32_t* ot, uint32_t* og, int8_t* oc, int8_t* final_,
              int8_t* value, int16_t* parent, int cap) {
  init_tables();
  int n = 0, i = 0;
  uint32_t empty = ~(t | g) & FULL;
  while (empty) {
    int sq = __builtin_ctz(empty);
    empty &= empty - 1;
    uint32_t g2 = g | (1u << sq);
    auto emit = [&](uint32_t a, uint32_t b, int cc, int fin, int val) {
      if (n < cap) { ot[n] = a; og[n] = b; oc[n] = (int8_t)cc; final_[n] = (int8_t)fin; value[n] = (int8_t)val; parent[n] = (int16_t)i; }
      n++;
    };
    if (trapped(t, g2)) emit(t, g2, c, 1, 1);
    else if (placed + 1 == 20) emit(t, g2, c, 1, -tb_value(t, g2, 1));
    else {
      uint32_t occ = t | g2;
      uint32_t tt = t;
      while (tt) {
        int f = __builtin_ctz(tt);
        tt &= tt - 1;
        uint32_t steps = nbr[f] & ~occ & FULL;
        while (steps) {
          int m = __builtin_ctz(steps);
          steps &= steps - 1;
          uint32_t t2 = (t ^ (1u << f)) | (1u << m);
          if (trapped(t2, g2)) emit(t2, g2, c, 1, 1);
          else emit(t2, g2, c, 0, 0);
        }
        for (int k = 0; k < njmp[f]; k++) {
          int mid = jmp[f][k].mid, to = jmp[f][k].to;
          if (!((g2 >> mid) & 1) || ((occ >> to) & 1)) continue;
          uint32_t t2 = (t ^ (1u << f)) | (1u << to), g3 = g2 ^ (1u << mid);
          if (c + 1 >= 5) emit(t2, g3, c + 1, 1, -1);
          else if (trapped(t2, g3)) emit(t2, g3, c + 1, 1, 1);
          else emit(t2, g3, c + 1, 0, 0);
        }
      }
    }
    i++;
  }
  return n;
}

// Exact movement-phase value for the side to move (1, 0, -1), or 2 when the position is outside the table.
int mv_value(uint32_t t, uint32_t g, int side) {
  init_tables();
  if (!g_map || __builtin_popcount(t) != 4 || __builtin_popcount(g) < 16 || __builtin_popcount(g) > 20) return 2;
  if (trapped(t, g)) return 2;
  return tb_value(t, g, side);
}

// Tiger-to-move placement position: each tiger move, with final[k] = 1 and value[k] the goats' result (+1 trap, -1 fifth
// capture), or final[k] = 0 and the goat-to-move position reached (ot, og, oc). Returns the number of moves.
int pl_tiger_children(uint32_t t, uint32_t g, int c, uint32_t* ot, uint32_t* og, int8_t* oc, int8_t* final_, int8_t* value, int cap) {
  init_tables();
  int n = 0;
  uint32_t occ = t | g, tt = t;
  auto emit = [&](uint32_t a, uint32_t b, int cc, int fin, int val) {
    if (n < cap) { ot[n] = a; og[n] = b; oc[n] = (int8_t)cc; final_[n] = (int8_t)fin; value[n] = (int8_t)val; }
    n++;
  };
  while (tt) {
    int f = __builtin_ctz(tt);
    tt &= tt - 1;
    uint32_t steps = nbr[f] & ~occ & FULL;
    while (steps) {
      int m = __builtin_ctz(steps);
      steps &= steps - 1;
      uint32_t t2 = (t ^ (1u << f)) | (1u << m);
      if (trapped(t2, g)) emit(t2, g, c, 1, 1); else emit(t2, g, c, 0, 0);
    }
    for (int k = 0; k < njmp[f]; k++) {
      int mid = jmp[f][k].mid, to = jmp[f][k].to;
      if (!((g >> mid) & 1) || ((occ >> to) & 1)) continue;
      uint32_t t2 = (t ^ (1u << f)) | (1u << to), g2 = g ^ (1u << mid);
      if (c + 1 >= 5) emit(t2, g2, c + 1, 1, -1);
      else if (trapped(t2, g2)) emit(t2, g2, c + 1, 1, 1);
      else emit(t2, g2, c + 1, 0, 0);
    }
  }
  return n;
}

// Mean, over the legal moves of the side to move, of the mover's exact result after the move (+1 win, 0 draw,
// -1 loss): the position's value against an opponent who plays a uniformly random move. Movement phase from the
// table; placement phase (placed goats placed so far) by exact search. *n receives the number of moves; returns -2
// when the position is outside the table.
double reply_mean(uint32_t t, uint32_t g, int side, int placed, int c, int* count) {
  init_tables();
  double sum = 0;
  int n = 0;
  if (placed >= 20) {
    if (!g_map || __builtin_popcount(t) != 4 || __builtin_popcount(g) < 16 || __builtin_popcount(g) > 20) return -2;
    Child out[128];
    n = children(t, g, side, 20 - __builtin_popcount(g), out);
    for (int i = 0; i < n; i++) {
      const Child& ch = out[i];
      sum += ch.kind == TWIN ? 1 : ch.kind == TLOSS ? -1 : ch.kind == TDRAW ? 0 : -tb_value(ch.t, ch.g, ch.side);
    }
  } else if (side == 0) {
    uint64_t nodes = 0;
    uint32_t empty = ~(t | g) & FULL;
    while (empty) {
      int sq = __builtin_ctz(empty);
      empty &= empty - 1;
      uint32_t g2 = g | (1u << sq);
      n++;
      if (trapped(t, g2)) sum += 1;
      else if (placed + 1 == 20) sum += -tb_value(t, g2, 1);
      else sum += -pl_search(t, g2, 1, placed + 1, c, -1, 1, nodes);
    }
  } else {
    uint64_t nodes = 0;
    uint32_t occ = t | g, tt = t;
    while (tt) {
      int f = __builtin_ctz(tt);
      tt &= tt - 1;
      uint32_t steps = nbr[f] & ~occ & FULL;
      while (steps) {
        int m = __builtin_ctz(steps);
        steps &= steps - 1;
        uint32_t t2 = (t ^ (1u << f)) | (1u << m);
        n++;
        sum += trapped(t2, g) ? -1 : -pl_search(t2, g, 0, placed, c, -1, 1, nodes);
      }
      for (int k = 0; k < njmp[f]; k++) {
        int mid = jmp[f][k].mid, to = jmp[f][k].to;
        if (!((g >> mid) & 1) || ((occ >> to) & 1)) continue;
        uint32_t t2 = (t ^ (1u << f)) | (1u << to), g2 = g ^ (1u << mid);
        n++;
        sum += c + 1 >= 5 ? 1 : trapped(t2, g2) ? -1 : -pl_search(t2, g2, 0, placed, c + 1, -1, 1, nodes);
      }
    }
  }
  if (count) *count = n;
  return n ? sum / n : 0.0;
}

// Raw table entry for a movement-phase position (side to move), or -1 outside the table: 0 draw, else (dtm << 1) | loss.
int mv_raw(uint32_t t, uint32_t g, int side) {
  init_tables();
  if (!g_map || __builtin_popcount(t) != 4 || __builtin_popcount(g) < 16 || __builtin_popcount(g) > 20) return -1;
  if (trapped(t, g)) return -1;
  return g_map[encode(t, g, side)];
}
}

