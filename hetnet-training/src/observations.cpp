#include "hetnet/environment.hpp"
namespace hetnet {
std::vector<std::string> Environment::FeatureNames() const
{
        if (c.stateMode == "compact")
        {
            std::vector<std::string> names = {"hour_sin", "hour_cos", "horizon_remaining",
                "active_fraction", "demand_norm", "scheduler_phase", "network_qos_ratio",
                "network_delivery_ratio"};
            for (uint32_t b = 0; b <= c.sbs; ++b)
                for (const auto& name : {"on", "utilization", "requested_load_bounded",
                    "regional_demand_norm", "regional_active_fraction", "served_active_fraction",
                    "served_demand_norm", "delivered_norm", "unmet_demand_norm", "qos_ratio",
                    "potential_rx_scaled", "regional_session_remaining_norm", "switch_age_bounded", "switch_cooldown_norm"})
                    names.push_back("bs" + std::to_string(b) + "_" + name);
            for (uint32_t b = 1; b <= c.sbs; ++b)
                for (const auto& key : {"waking", "wake_remaining_norm"})
                    names.push_back("bs" + std::to_string(b) + "_" + key);
            return names;
        }
        std::vector<std::string> names = {"hour_sin", "hour_cos", "horizon_remaining",
            "active_fraction", "demand_norm", "scheduler_phase"};
        for (uint32_t b = 0; b <= c.sbs; ++b)
            for (const auto& name : {"on", "utilization", "requested_load_bounded", "regional_demand_norm"})
                names.push_back("bs" + std::to_string(b) + "_" + name);
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            names.push_back("ue" + std::to_string(u) + "_demand_norm");
            names.push_back("ue" + std::to_string(u) + "_session_remaining_norm");
            for (uint32_t b = 0; b <= c.sbs; ++b)
                names.push_back("ue" + std::to_string(u) + "_bs" + std::to_string(b) + "_loss_scaled");
        }
        for (uint32_t b = 0; b <= c.sbs; ++b)
            names.push_back("bs" + std::to_string(b) + "_switch_cooldown_norm");
        for (uint32_t b = 1; b <= c.sbs; ++b)
            for (const auto& key : {"waking", "wake_remaining_norm"})
                names.push_back("bs" + std::to_string(b) + "_" + key);
        return names;
    }

std::vector<double> Environment::Observe() const
{
        const double time = Simulator::Now().GetSeconds();
        const double phase = Hour(time) * 2 * PI / 24;
        std::vector<double> state = {std::sin(phase), std::cos(phase),
            std::max(0.0, (c.warmup + c.duration - time) / c.duration),
            double(snapshot.active) / c.ues, snapshot.demand / (c.ues * c.maxDemand),
            double(step) / steps}; // Encodes cyclic scheduler priority exactly.
        if (c.stateMode == "compact")
        {
            state.push_back(snapshot.qosRatio);
            state.push_back(snapshot.demand > 0 ? snapshot.delivered / snapshot.demand : 1);
            const auto stations = GetStationStats();
            for (uint32_t b = 0; b <= c.sbs; ++b)
            {
                const auto& x = stations[b];
                const double load = snapshot.requested[b] / c.rbs;
                const double age = std::max(0.0, time - lastSwitch[b]) / c.dt;
                state.insert(state.end(), {double(on[b]), snapshot.utilization[b], load / (1 + load),
                    snapshot.regionalDemand[b] / (c.ues * c.maxDemand),
                    double(x.regionalActive) / c.ues, double(x.servedActive) / c.ues,
                    x.demand / (c.ues * c.maxDemand), x.delivered / (c.ues * c.maxDemand),
                    std::max(0.0, x.demand - x.delivered) / (c.ues * c.maxDemand),
                    x.servedActive ? double(x.satisfied) / x.servedActive : 1,
                    x.regionalActive ? (x.rxSum / x.regionalActive + 150) / 200 : 0,
                    x.regionalActive ? x.remainingSum / (x.regionalActive * c.session) : 0,
                    age / (1 + age),
                    b == 0 || c.minSwitchInterval == 0 ? 0 :
                        std::max(0.0, c.minSwitchInterval - (time - lastSwitch[b])) / c.minSwitchInterval});
            }
            for (double x : state) NS_ABORT_MSG_IF(!std::isfinite(x), "Nonfinite observation");
            for (uint32_t b = 1; b <= c.sbs; ++b) {
            state.push_back(waking[b] ? 1.0 : 0.0);
            state.push_back(waking[b] && c.wakeDelay > 0 ?
                std::max(0.0, wakeComplete[b] - time) / c.wakeDelay : 0.0);
        }
        NS_ABORT_MSG_IF(state.size() != FeatureNames().size(), "Feature schema mismatch");
        return state;
        }
        for (uint32_t b = 0; b <= c.sbs; ++b)
        {
            const double load = snapshot.requested[b] / c.rbs;
            state.insert(state.end(), {double(on[b]), snapshot.utilization[b], load / (1 + load),
                snapshot.regionalDemand[b] / (c.ues * c.maxDemand)});
        }
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            state.push_back(users[u].demand / c.maxDemand);
            state.push_back(users[u].demand > 0 ? std::max(0.0, users[u].end - time) / c.session : 0);
            for (uint32_t b = 0; b <= c.sbs; ++b) state.push_back(loss[u][b] / 200.0);
        }
        for (uint32_t b = 0; b <= c.sbs; ++b)
            state.push_back(b == 0 || c.minSwitchInterval == 0 ? 0 :
                std::max(0.0, c.minSwitchInterval - (time - lastSwitch[b])) / c.minSwitchInterval);
        for (double x : state) NS_ABORT_MSG_IF(!std::isfinite(x), "Nonfinite observation");
        for (uint32_t b = 1; b <= c.sbs; ++b) {
            state.push_back(waking[b] ? 1.0 : 0.0);
            state.push_back(waking[b] && c.wakeDelay > 0 ?
                std::max(0.0, wakeComplete[b] - time) / c.wakeDelay : 0.0);
        }
        NS_ABORT_MSG_IF(state.size() != FeatureNames().size(), "Feature schema mismatch");
        return state;
    }

std::vector<StationStats> Environment::GetStationStats() const
{
        std::vector<StationStats> out(c.sbs + 1);
        const double now = Simulator::Now().GetSeconds();
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            const auto& user = users[u];
            if (user.demand <= 0) continue;
            auto& r = out[region[u]];
            ++r.regionalActive;
            r.rxSum += c.smallTx - loss[u][region[u]];
            r.remainingSum += std::max(0.0, user.end - now);
            // Macro potential channel statistics cover all active users.
            ++out[0].regionalActive;
            out[0].rxSum += c.macroTx - loss[u][0];
            out[0].remainingSum += std::max(0.0, user.end - now);
            if (user.serving < 0) continue;
            auto& s = out[user.serving];
            ++s.servedActive;
            s.demand += user.demand;
            s.delivered += user.delivered;
            s.satisfied += user.qos;
        }
        return out;
    }
}
