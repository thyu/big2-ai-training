// D policy self-play smoke: seat 0 = choose_policy (full inputs, V-gated pass),
// seats 1-3 = rule L1. 50 deals. Expect well above 0.25 (parity passed).
// Build: g++ -std=c++17 -I include -I src src/poker_engine.cpp src/nn_value.cpp
//   src/nn_value_q.cpp src/nn_policy.cpp src/ai_policy.cpp tools/selfplay_d.cpp -o /tmp/selfplay_d
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ai_policy.hpp"
#include "nn_value.hpp"

using namespace big2;

static std::vector<Card> rm_cards(std::vector<Card> h, const std::vector<Card>& take) {
    for (auto& w : take)
        for (auto it = h.begin(); it != h.end(); ++it)
            if (*it == w) { h.erase(it); break; }
    return h;
}

int main(int argc, char** argv) {
    Rules rules;
    int wins = 0;
    int N = 50;
    int base = 3;
    int sims = 0;
    if (argc > 1) base = atoi(argv[1]);
    if (argc > 2) sims = atoi(argv[2]);
    if (argc > 3) N = atoi(argv[3]);
    Ai weak(1);
    for (int g = 0; g < N; g++) {
        auto hands = deal4();
        for (auto& h : hands) sort_cards(h, rules);
        std::vector<std::vector<Card>> hh(hands.begin(), hands.end());
        size_t turn = find_leader(hh, rules);
        bool first = true;
        std::optional<Combo> table;
        std::vector<Card> played;
        std::array<size_t, 4> sizes;
        for (int i = 0; i < 4; i++) sizes[i] = hands[i].size();
        RoundStats cur[4] = {}, prv[4] = {};
        struct TR {
            size_t lead, start, count;
            std::vector<size_t> pass;
            size_t win;
        };
        std::vector<TR> closed;
        size_t clead = 0, cstart = 0, last = turn;
        std::vector<size_t> cpass;
        bool copen = false;
        uint8_t passes = 0;
        int w = -1;
        auto upd = [&](size_t s, const Combo* mv, bool lead, bool passed) {
            if (passed) {
                cur[s].passes++;
                return;
            }
            cur[s].shed += (int)mv->cards.size();
            if (lead) cur[s].leads++;
            using CT = ComboType;
            if (mv->type == CT::Single) cur[s].singles++;
            else if (mv->type == CT::Pair) cur[s].pairs++;
            else if (mv->type == CT::Triple) cur[s].triples++;
            else cur[s].fives++;
            if (lead && mv->cards.size() == 5) cur[s].five_leads++;
            for (auto& c : mv->cards)
                if (c.rank.v == 12) { cur[s].twos++; break; }
        };
        for (int guard = 0; guard < 20000; guard++) {
            auto& hd = hands[turn];
            bool holds = false;
            for (auto& c : hd)
                if (c.is_3d()) holds = true;
            bool lead = !table.has_value();
            std::optional<Combo> mv;
            if (first && holds) {
                if (!table.has_value()) {
                    Combo c;
                    c.type = ComboType::Single;
                    c.five_kind = big2::FiveKind::Straight;
                    c.cards = {Card{Rank{0}, Suit::Diamonds}};
                    mv = c;
                } else {
                    mv = weak.choose(hd, table, rules);
                    bool has = mv.has_value();
                    if (mv.has_value()) {
                        bool h3 = false;
                        for (auto& c : mv->cards)
                            if (c.is_3d()) h3 = true;
                        if (!h3) {
                            Combo c;
                            c.type = ComboType::Single;
                            c.five_kind = big2::FiveKind::Straight;
                            c.cards = {Card{Rank{0}, Suit::Diamonds}};
                            if (beats(c, *table, rules))
                                mv = c;
                            else
                                mv = std::nullopt;
                        }
                    }
                }
            } else if (turn == 0) {
                std::vector<PolicyTrick> hist;
                for (auto& tr : closed) {
                    PolicyTrick pt;
                    pt.leader = tr.lead;
                    for (size_t k = tr.start; k < tr.start + tr.count; k++) {
                        pt.cards.push_back(played[k]);
                    }
                    pt.passers = tr.pass;
                    pt.winner = tr.win;
                    pt.has_winner = true;
                    hist.push_back(std::move(pt));
                }
                if (copen) {
                    PolicyTrick pt;
                    pt.leader = clead;
                    for (size_t k = cstart; k < played.size(); k++) {
                        pt.cards.push_back(played[k]);
                    }
                    pt.passers = cpass;
                    pt.has_winner = false;
                    hist.push_back(std::move(pt));
                }
                std::array<int, 4> tq = {0, 0, 0, 0};
                PolicyStats mst[4];
                for (int i = 0; i < 4; i++) {
                    mst[i].passes = cur[i].passes;
                    mst[i].plays = cur[i].singles + cur[i].pairs + cur[i].triples + cur[i].fives;
                    mst[i].leads = cur[i].leads;
                    mst[i].five_leads = cur[i].five_leads;
                    mst[i].pairs = cur[i].pairs;
                    mst[i].triples = cur[i].triples;
                    mst[i].singles = cur[i].singles;
                    mst[i].fives = cur[i].fives;
                    mst[i].twos = cur[i].twos;
                    mst[i].shed = cur[i].shed;
                }
                big2::DKnobs kn;
                kn.base = base;
                kn.sims = sims;
                kn.mem_a = 0.6; kn.mem_b = 0.4; kn.typing_on = false;
                kn.temp = 0.3; kn.pass_bias = 0.1;
                mv = choose_policy(hd, table, played, sizes, 0, tq, cur, prv, mst,
                                   hist, 0, 0, rules, 4, kn);
            } else {
                mv = weak.choose(hd, table, rules);
            }
            if (mv.has_value()) {
                if (lead) {
                    clead = turn;
                    cstart = played.size();
                    cpass.clear();
                    copen = true;
                }
                upd(turn, &*mv, lead, false);
                for (auto& c : mv->cards) played.push_back(c);
                hd = rm_cards(hd, mv->cards);
                sizes[turn] = hd.size();
                table = mv;
                last = turn;
                passes = 0;
                first = false;
                if (hd.empty()) {
                    w = (int)turn;
                    break;
                }
                turn = (turn + 1) % 4;
                continue;
            }
            if (!table.has_value()) {
                turn = (turn + 1) % 4;
                continue;
            }
            upd(turn, nullptr, false, true);
            cpass.push_back(turn);
            passes++;
            if (passes >= 3) {
                if (copen) {
                    TR tr{clead, cstart, played.size() - cstart, cpass, last};
                    closed.push_back(std::move(tr));
                    copen = false;
                }
                turn = last;
                table.reset();
                passes = 0;
            } else {
                turn = (turn + 1) % 4;
            }
        }
        if (w == 0) wins++;
        printf("deal %d winner %d\n", g, w);
    }
    printf("D wins %d/%d = %.2f (fair 0.25)\n", wins, N, (double)wins / N);
    return 0;
}
