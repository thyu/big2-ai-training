// M3 python bridge: exposes poker_engine to the DMC trainer.
// Build (from big2_cpp/):
//   .venv-m3/bin/python -m pybind11 --includes  (for flags)
//   c++ -O2 -shared -std=c++17 -fPIC <flags> -Iinclude -Isrc \
//     src/poker_engine.cpp src/nn_value.cpp python/big2env.cpp \
//     -o python/big2env<EXT_SUFFIX>
// Cards are ints 0..51 (idx = rank*4 + suit; suit D=0 C=1 H=2 S=3).
// Combos are dicts {type:int, five_kind:int, cards:[int]} (sorted).
// ComboType: single=0 pair=1 triple=2 bomb=3 five=4.
// FiveKind: straight=0 flush=1 fullhouse=2 fourkind=3 straightflush=4.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>

#include <nn_value.hpp>  // game headers via -I $BIG2_GAME_DIR/big2_cpp/{include,src}

namespace py = pybind11;
using namespace big2;

static Card from_idx(int i) {
    Card c;
    c.rank.v = (uint8_t)(i / 4);
    c.suit = (Suit)(i % 4);
    return c;
}
static int to_idx(const Card& c) {
    int s = 0;
    switch (c.suit) {
        case Suit::Diamonds: s = 0; break;
        case Suit::Clubs: s = 1; break;
        case Suit::Hearts: s = 2; break;
        case Suit::Spades: s = 3; break;
    }
    return c.rank.v * 4 + s;
}
static std::vector<Card> to_hand(const std::vector<int>& v) {
    std::vector<Card> h;
    for (int i : v) h.push_back(from_idx(i));
    return h;
}
static py::dict to_pycombo(const Combo& c) {
    py::dict d;
    int t = 0;
    if (c.type == ComboType::Single) t = 0;
    else if (c.type == ComboType::Pair) t = 1;
    else if (c.type == ComboType::Triple) t = 2;
    else if (c.type == ComboType::BombFour) t = 3;
    else t = 4;
    d["type"] = t;
    d["five_kind"] = (int)c.five_kind;
    std::vector<int> cards;
    for (auto& k : c.cards) cards.push_back(to_idx(k));
    d["cards"] = cards;
    return d;
}
static std::optional<Combo> from_pycombo(const py::dict& d, const Rules& r) {
    // Rebuild via classify (validates legality the same way the game does).
    std::vector<int> ci = d["cards"].cast<std::vector<int>>();
    std::vector<Card> cards = to_hand(ci);
    return classify(cards, r);
}

PYBIND11_MODULE(big2env, m) {
    m.doc() = "Big2 C++ engine for M3 self-play";
    m.def(
        "deal4", []() {
            auto h = deal4();
            std::vector<std::vector<int>> out;
            for (auto& x : h) {
                std::vector<int> v;
                for (auto& c : x) v.push_back(to_idx(c));
                out.push_back(v);
            }
            return out;
        },
        "4 hands of 13 card idx");
    m.def(
        "deal1v1", []() {
            auto d = deal1v1();
            auto conv = [](const std::vector<Card>& h) {
                std::vector<int> v;
                for (auto& c : h) v.push_back(to_idx(c));
                return v;
            };
            return py::make_tuple(conv(d.a), conv(d.b), conv(d.dead));
        });
    m.def(
        "legal_moves",
        [](const std::vector<int>& hand, py::object table) {
            Rules r;
            std::optional<Combo> t;
            if (!table.is_none()) t = from_pycombo(table.cast<py::dict>(), r);
            auto L = Ai::legals(to_hand(hand), t, r);
            py::list out;
            for (auto& c : L) out.append(to_pycombo(c));
            return out;
        },
        "all legal combos (pass = empty result when table set)");
    m.def(
        "beats",
        [](py::dict a, py::dict b) {
            Rules r;
            auto ca = from_pycombo(a, r).value();
            auto cb = from_pycombo(b, r).value();
            return beats(ca, cb, r);
        });
    m.def(
        "classify", [](const std::vector<int>& cards) -> py::object {
            Rules r;
            auto c = classify(to_hand(cards), r);
            if (!c.has_value()) return py::none();
            return to_pycombo(*c);
        });
    m.def(
        "ai_choose",
        [](const std::vector<int>& hand, py::object table, int level) -> py::object {
            Rules r;
            std::optional<Combo> t;
            if (!table.is_none()) t = from_pycombo(table.cast<py::dict>(), r);
            Ai ai((uint8_t)level);
            auto mv = ai.choose(to_hand(hand), t, r);
            if (!mv.has_value()) return py::none();
            return to_pycombo(*mv);
        },
        "rule bot (level 0/1/2, default rules)");
    m.def(
        "encode_state2",
        [](const std::vector<std::vector<int>>& hands, size_t me, py::object table,
           const std::vector<int>& played, const std::vector<int>& tourney,
           const std::vector<int>& cur20, const std::vector<int>& prev20,
           size_t n) {
            Rules r;
            std::optional<Combo> t;
            if (!table.is_none()) t = from_pycombo(table.cast<py::dict>(), r);
            std::vector<std::vector<Card>> h;
            for (auto& x : hands) h.push_back(to_hand(x));
            int tq[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < 4 && i < tourney.size(); i++) tq[i] = tourney[i];
            RoundStats cs[4], ps[4];
            for (size_t i = 0; i < 4; i++) {
                if (i * 5 + 4 < cur20.size()) {
                    cs[i].passes = cur20[i * 5];
                    cs[i].singles = cur20[i * 5 + 1];
                    cs[i].pairs = cur20[i * 5 + 2];
                    cs[i].triples = cur20[i * 5 + 3];
                    cs[i].fives = cur20[i * 5 + 4];
                }
                if (i * 5 + 4 < prev20.size()) {
                    ps[i].passes = prev20[i * 5];
                    ps[i].singles = prev20[i * 5 + 1];
                    ps[i].pairs = prev20[i * 5 + 2];
                    ps[i].triples = prev20[i * 5 + 3];
                    ps[i].fives = prev20[i * 5 + 4];
                }
            }
            float x[M2_DX];
            encode_m2(x, h, me, t, to_hand(played), tq, cs, ps, r, n);
            return std::vector<float>(x, x + M2_DX);
        },
        "226-float state: v1 182 + tourney[4]/100 + cur/prev behavior 20+20");
    m.def(
        "score_win", [](const std::vector<int>& left) {
            std::vector<size_t> l(left.begin(), left.end());
            return score_win(l);
        });
    m.def(
        "find_leader", [](const std::vector<std::vector<int>>& hands) {
            std::vector<std::vector<Card>> h;
            for (auto& x : hands) h.push_back(to_hand(x));
            Rules r;
            return find_leader(h, r);
        });
    m.def(
        "encode_state",
        [](const std::vector<std::vector<int>>& hands, size_t me, py::object table,
           const std::vector<int>& played, size_t n) {
            Rules r;
            std::optional<Combo> t;
            if (!table.is_none()) t = from_pycombo(table.cast<py::dict>(), r);
            std::vector<std::vector<Card>> h;
            for (auto& x : hands) h.push_back(to_hand(x));
            float x[M1_DX];
            encode_m1(x, h, me, t, to_hand(played), r, n);
            return std::vector<float>(x, x + M1_DX);
        },
        "182-float state (same layout as dump_m1/nn_value)");
}
