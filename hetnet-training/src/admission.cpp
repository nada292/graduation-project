#include "hetnet/environment.hpp"

namespace hetnet {
void Environment::AdmitSbsFirst()
{
    for (auto& user : users) {
        user.serving = -1;
        user.serviceTarget = 0;
        user.allocated = 0;
        user.requested = 0;
    }
    struct Candidate { uint32_t bs; double sinr, rx; };
    std::vector<double> loads(c.sbs + 1, 0);
    const double noise = Watt(-174 + 10 * std::log10(c.bandwidth / c.rbs) + c.noiseFigure);
    const double macroW = Watt(c.macroTx), smallW = Watt(c.smallTx);
    std::vector<double> optimisticBase;
    bool optimisticValid = false;
    auto tryTarget = [&](uint32_t u, uint32_t bs, double target) {
        // At fixed loads, changing this trial's association cannot change other
        // users' rates. Reuse them until a committed load/association change.
        if (!optimisticValid) { optimisticBase = Rates(loads); optimisticValid = true; }
        const auto oldUser = users[u];
        users[u].serving = static_cast<int>(bs);
        users[u].serviceTarget = target;
        // Adding a user cannot lower the least feasible aggregate loads.
        // Rates at admitted loads are optimistic: reject impossible RB sums
        // before solving. Reuse only this snapshot's accepted load lower bound.
        const double trialRate = Rates(loads, u)[u];
        std::vector<double> needed(c.sbs + 1, 0);
        for (uint32_t v = 0; v < c.ues; ++v) {
            if (users[v].serving < 0) continue;
            const auto b = static_cast<uint32_t>(users[v].serving);
            const double rate = v == u ? trialRate : optimisticBase[v];
            needed[b] += rate > 0 ? std::ceil(users[v].serviceTarget / rate) : c.rbs + 1;
            if (needed[b] > c.rbs) { users[u] = oldUser; return false; }
        }
        // Rates and the cheap capacity rejection above do not mutate other users.
        auto before = users;
        before[u] = oldUser;
        const auto [trialLoads, rates] = SolveAllocation(loads);
        for (uint32_t v = 0; v < c.ues; ++v) {
            if (users[v].serving >= 0 && rates[v] * users[v].allocated + EPS < users[v].serviceTarget) {
                users = before;
                return false;
            }
        }
        loads = trialLoads;
        optimisticValid = false;
        return true;
    };
    for (uint32_t k = 0; k < c.ues; ++k) {
        const uint32_t u = (k + step) % c.ues;
        if (users[u].demand <= 0) continue;
        auto rankSbs = [&]() {
        std::vector<Candidate> candidates;
        double interference = noise;
        for (uint32_t b = 0; b <= c.sbs; ++b)
            if (on[b]) interference += loads[b] * (b == 0 ? macroW : smallW) * gain[u][b] / c.rbs;
        for (uint32_t b = 1; b <= c.sbs; ++b) {
            if (!on[b]) continue;
            const double rx = c.smallTx - loss[u][b];
            if (rx < c.sensitivity) continue;
            const double signal = smallW * gain[u][b] / c.rbs;
            const double sinr = signal / std::max(noise, interference - loads[b] * signal);
            candidates.push_back({b, sinr, rx});
        }
        std::stable_sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
            if (a.sinr != b.sinr) return a.sinr > b.sinr;
            if (a.rx != b.rx) return a.rx > b.rx;
            // Geometry is needed only for the final tie-break, not every candidate.
            const auto ue = ueNodes.Get(u)->GetObject<MobilityModel>();
            return ue->GetDistanceFrom(bsNodes.Get(a.bs)->GetObject<MobilityModel>()) <
                   ue->GetDistanceFrom(bsNodes.Get(b.bs)->GetObject<MobilityModel>());
        });
        return candidates;
        };
        const auto candidates = rankSbs();
        // Ranking is a snapshot of already-admitted loads. Every trial re-solves
        // actual loads and checks ALL targets, including interference at other BSs.
        auto attempt = [&](uint32_t bs, double target) { return tryTarget(u, bs, target); };
        // Recovery is transactional: lower only above-QoS targets, solve from zero
        // because loads may decrease, and commit only if the new user is admitted.
        auto recover = [&](bool useSbs) {
            const auto before = users;
            const auto oldLoads = loads;
            bool changed = false;
            for (auto& user : users) {
                if (user.serving < 0) continue;
                const double floor = std::min(c.minQos, user.demand);
                if (user.serviceTarget > floor) { user.serviceTarget = floor; changed = true; }
            }
            if (!changed) return false;
            const auto reduced = SolveAllocation();
            loads = reduced.first;
            optimisticValid = false;
            bool feasible = true;
            for (uint32_t v = 0; v < c.ues; ++v)
                if (users[v].serving >= 0 && reduced.second[v] * users[v].allocated + EPS < users[v].serviceTarget)
                    feasible = false;
            if (feasible) {
                const double minimum = std::min(c.minQos, users[u].demand);
                if (useSbs) {
                    for (const auto& candidate : rankSbs())
                        if (attempt(candidate.bs, minimum)) return true;
                } else if (attempt(0, minimum)) return true;
            }
            users = before;
            loads = oldLoads;
            optimisticValid = false;
            return false;
        };
        bool accepted = false;
        const double minimum = std::min(c.minQos, users[u].demand);
        for (uint32_t phase = 0; phase < 2 && !accepted; ++phase) {
            const double target = phase == 0 ? users[u].demand : minimum;
            if (phase == 1 && target == users[u].demand) continue;
            for (const auto& candidate : candidates)
                if (attempt(candidate.bs, target)) { accepted = true; break; }
        }
        if (!accepted) accepted = recover(true);
        if (!accepted && on[0] && c.macroTx - loss[u][0] >= c.sensitivity) {
            accepted = attempt(0, users[u].demand);
            if (!accepted && minimum < users[u].demand) accepted = attempt(0, minimum);
            if (!accepted) recover(false);
        }
    }
    // Admit everybody we can before spending spare resources on whole-demand upgrades.
    for (uint32_t k = 0; k < c.ues; ++k) {
        const uint32_t u = (k + step) % c.ues;
        if (users[u].serving >= 0 && users[u].serviceTarget < users[u].demand)
            tryTarget(u, static_cast<uint32_t>(users[u].serving), users[u].demand);
    }
}

void Environment::AdmitUsers()
{
    for (auto& user : users) {
        user.serving = -1;
        user.serviceTarget = std::min(c.minQos, user.demand);
    }
    auto feasible = [&]() {
        const auto [loads, rates] = SolveAllocation();
        for (uint32_t u = 0; u < c.ues; ++u)
            if (users[u].serving >= 0 && rates[u] * users[u].allocated + EPS < users[u].serviceTarget)
                return false;
        return true;
    };
    for (uint32_t k = 0; k < c.ues; ++k) {
        const uint32_t u = (k + step) % c.ues;
        if (users[u].demand <= 0) continue;
        std::vector<uint32_t> candidates;
        for (uint32_t b = 0; b <= c.sbs; ++b)
            if (on[b] && (b == 0 ? c.macroTx : c.smallTx) - loss[u][b] >= c.sensitivity)
                candidates.push_back(b);
        std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
            if ((a == 0) != (b == 0)) return a != 0;
            return loss[u][a] < loss[u][b];
        });
        for (uint32_t b : candidates) {
            const auto before = users;
            users[u].serving = static_cast<int>(b);
            if (feasible()) break;
            users = before;
        }
    }
    // Whole-demand upgrades must preserve every admitted service target.
    for (uint32_t k = 0; k < c.ues; ++k) {
        const uint32_t u = (k + step) % c.ues;
        if (users[u].serving < 0) continue;
        const auto before = users;
        users[u].serviceTarget = users[u].demand;
        if (!feasible()) users = before;
    }
}
}
