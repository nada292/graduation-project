#include "hetnet/environment.hpp"
namespace hetnet {
std::vector<double> Environment::Rates(const std::vector<double>& loads, uint32_t onlyUser) const
{
        const double rbHz = c.bandwidth / c.rbs; // Abstract equal-frequency resources.
        const double noise = Watt(-174 + 10 * std::log10(rbHz) + c.noiseFigure);
        const double macroW = Watt(c.macroTx), smallW = Watt(c.smallTx);
        std::vector<double> rates(c.ues, 0);
        const uint32_t first = onlyUser < c.ues ? onlyUser : 0;
        const uint32_t end = onlyUser < c.ues ? onlyUser + 1 : c.ues;
        for (uint32_t u = first; u < end; ++u)
        {
            const int serving = users[u].serving;
            if (users[u].demand <= 0 || serving < 0) continue;
            double signal = 0, interference = 0;
            for (uint32_t b = 0; b <= c.sbs; ++b)
            {
                if (!on[b]) continue;
                const double received = (b == 0 ? macroW : smallW) * gain[u][b] / c.rbs;
                if (static_cast<int>(b) == serving) signal = received;
                else interference += loads[b] * received;
            }
            rates[u] = rbHz * std::log2(1 + signal / (interference + noise)) / 1e6;
            NS_ABORT_MSG_IF(!std::isfinite(rates[u]) || rates[u] < 0, "Invalid RB rate");
        }
        return rates;
    }

void Environment::Allocate(const std::vector<double>& rates)
{
        for (auto& user : users) { user.allocated = 0; user.requested = 0; }
        std::vector<std::vector<uint32_t>> members(c.sbs + 1);
        std::vector<uint32_t> capped(c.ues, 0);
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            if (users[u].demand <= 0 || users[u].serving < 0) continue;
            users[u].requested = rates[u] > 0
                ? std::min(1e12, std::ceil((users[u].serviceTarget > 0 ? users[u].serviceTarget : users[u].demand) / rates[u])) : 1e12;
            capped[u] = static_cast<uint32_t>(std::min<double>(c.rbs, users[u].requested));
            members[users[u].serving].push_back(u);
        }
        for (auto& group : members)
        {
            if (group.empty()) continue;
            // Integer max-min RB allocation; cyclic priority changes each decision.
            const size_t offset = step % group.size();
            uint32_t remaining = c.rbs;
            bool granted = true;
            while (remaining && granted)
            {
                granted = false;
                for (size_t k = 0; k < group.size() && remaining; ++k)
                {
                    const uint32_t u = group[(offset + k) % group.size()];
                    if (users[u].allocated >= capped[u]) continue;
                    ++users[u].allocated;
                    --remaining;
                    granted = true;
                }
            }
        }
    }

void Environment::Evaluate()
{
        NS_ABORT_MSG_IF(on.size() != c.sbs + 1 || on[0] != 1, "Macro must stay on");
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            users[u].serving = -1;
            double best = c.sensitivity;
            if (users[u].demand <= 0) continue;
            for (uint32_t b = 0; b <= c.sbs; ++b)
            {
                if (!on[b]) continue;
                const double rx = (b == 0 ? c.macroTx : c.smallTx) - loss[u][b];
                if (rx >= best) { best = rx; users[u].serving = static_cast<int>(b); }
            }
        }
        if (c.association == "admission") AdmitUsers();
        if (c.association == "sbs-first") AdmitSbsFirst();
        if (c.association == "sinr")
        {
            // Two-stage deterministic estimate, NOT admission control or a global optimum.
            // First estimate loads under strongest-RX association and full overlap.
            const auto referenceRates = Rates(std::vector<double>(c.sbs + 1, 1.0));
            Allocate(referenceRates);
            std::vector<double> estimatedLoads(c.sbs + 1, 0);
            for (const auto& u : users)
                if (u.serving >= 0) estimatedLoads[u.serving] += double(u.allocated) / c.rbs;
            const double noise = Watt(-174 + 10 * std::log10(c.bandwidth / c.rbs) + c.noiseFigure);
            for (uint32_t u = 0; u < c.ues; ++u)
            {
                if (users[u].demand <= 0) continue;
                double best = -1;
                int selected = -1;
                double totalInterference = noise;
                for (uint32_t j = 0; j <= c.sbs; ++j)
                    if (on[j]) totalInterference += estimatedLoads[j] *
                        Watt(j == 0 ? c.macroTx : c.smallTx) * gain[u][j] / c.rbs;
                for (uint32_t b = 0; b <= c.sbs; ++b)
                {
                    if (!on[b] || (b == 0 ? c.macroTx : c.smallTx) - loss[u][b] < c.sensitivity)
                        continue;
                    const double signal = Watt(b == 0 ? c.macroTx : c.smallTx) * gain[u][b] / c.rbs;
                    const double interference = std::max(noise, totalInterference - estimatedLoads[b] * signal);
                    const double score = signal / interference;
                    if (score > best) { best = score; selected = static_cast<int>(b); }
                }
                users[u].serving = selected;
            }
        }
        // Mean RB-overlap interference is weighted by utilization. Starting at zero
        // gives the least fixed point; aggregate integer allocations increase only.
        const auto [loads, rates] = SolveAllocation();
        snapshot = Snapshot{};
        snapshot.requested.assign(c.sbs + 1, 0);
        snapshot.utilization = loads;
        snapshot.regionalDemand.assign(c.sbs + 1, 0);
        snapshot.powerByBs.assign(c.sbs + 1, 0);
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            auto& user = users[u];
            user.capacity = rates[u] * user.allocated;
            user.delivered = std::min(user.demand, user.capacity);
            user.sinr = std::expm1(rates[u] * 1e6 / (c.bandwidth / c.rbs) * std::log(2.0));
            user.qos = user.demand > 0 && user.delivered + EPS >= std::min(c.minQos, user.demand);
            NS_ABORT_MSG_IF(!std::isfinite(user.capacity) || !std::isfinite(user.delivered) ||
                            !std::isfinite(user.sinr) || user.delivered < 0 ||
                            user.delivered > user.demand + EPS ||
                            (user.serving < 0 && user.allocated != 0) ||
                            (user.serving >= 0 && !on[user.serving]), "Invalid service");
            if (user.demand <= 0) continue;
            ++snapshot.active;
            snapshot.fullSatisfied += user.delivered + EPS >= user.demand;
            snapshot.demand += user.demand;
            snapshot.delivered += user.delivered;
            snapshot.regionalDemand[region[u]] += user.demand;
            snapshot.satisfied += user.qos;
            snapshot.unmet += user.delivered + EPS < user.demand;
            snapshot.disconnected += user.serving < 0;
            if (user.serving >= 0) snapshot.requested[user.serving] += user.requested;
        }
        snapshot.qosRatio = snapshot.active ? double(snapshot.satisfied) / snapshot.active : 1;
        snapshot.regionalDemand[0] = snapshot.demand; // Macro potential region is the whole area.
        for (uint32_t b = 0; b <= c.sbs; ++b)
        {
            const double tx = Watt(b == 0 ? c.macroTx : c.smallTx);
            if (b == 0) snapshot.powerByBs[b] = c.macroTrx * c.macroP0 + c.macroSlope * tx * loads[b];
            else if (waking[b]) snapshot.powerByBs[b] = c.wakePower;
            else snapshot.powerByBs[b] = on[b]
                ? c.smallTrx * c.smallP0 + c.smallSlope * tx * loads[b] : c.sleepPower;
            snapshot.power += snapshot.powerByBs[b];
        }
        NS_ABORT_MSG_IF(snapshot.delivered > snapshot.demand + EPS ||
                        !std::isfinite(snapshot.power), "Invalid network metrics");
    }

std::pair<std::vector<double>, std::vector<double>> Environment::SolveAllocation(
    const std::vector<double>& initialLoads)
{
        std::vector<uint32_t> used(c.sbs + 1, 0);
        std::vector<double> loads(c.sbs + 1, 0), rates;
        if (!initialLoads.empty()) {
            NS_ABORT_MSG_IF(initialLoads.size() != loads.size(), "Invalid initial load shape");
            loads = initialLoads;
            for (uint32_t b = 0; b <= c.sbs; ++b) {
                NS_ABORT_MSG_IF(!std::isfinite(loads[b]) || loads[b] < 0 || loads[b] > 1,
                                "Invalid initial load");
                used[b] = static_cast<uint32_t>(std::lround(loads[b] * c.rbs));
            }
        }
        bool converged = false;
        const uint32_t bound = (c.sbs + 1) * c.rbs + 2;
        for (uint32_t iteration = 0; iteration < bound; ++iteration)
        {
            rates = Rates(loads);
            Allocate(rates);
            std::vector<uint32_t> next(c.sbs + 1, 0);
            for (const auto& user : users)
                if (user.serving >= 0) next[user.serving] += user.allocated;
            for (uint32_t b = 0; b <= c.sbs; ++b)
                NS_ABORT_MSG_IF(next[b] > c.rbs || next[b] < used[b],
                                "Invalid/nonmonotone allocation");
            if (next == used) { converged = true; break; }
            used = next;
            for (uint32_t b = 0; b <= c.sbs; ++b) loads[b] = double(used[b]) / c.rbs;
        }
        NS_ABORT_MSG_IF(!converged, "Allocation did not converge");
    return {loads, rates};
}
}
