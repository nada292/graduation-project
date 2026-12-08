#include "hetnet/environment.hpp"
namespace hetnet {
void Environment::SelfTest()
{
        users.assign(c.ues, User{});
        on.assign(c.sbs + 1, 1);
        waking.assign(c.sbs + 1, false);
        wakeComplete.assign(c.sbs + 1, 0);
        lastSwitch.assign(c.sbs + 1, 0);
        sessionIds.assign(c.ues, 0);
        Evaluate();
        NS_ABORT_MSG_IF(snapshot.active || snapshot.delivered != 0 || snapshot.qosRatio != 1,
                        "Idle test failed");
        const auto a = Observe();
        NS_ABORT_MSG_IF(a.size() != FeatureNames().size(), "Feature schema mismatch");
        for (auto& u : users) { u.demand = c.maxDemand; u.end = c.session; }
        Evaluate();
        for (uint32_t b = 1; b <= c.sbs; ++b) on[b] = 0;
        Evaluate();
        for (const auto& u : users)
            NS_ABORT_MSG_IF(u.serving > 0, "Sleeping cell served user");
        const double oldSensitivity = c.sensitivity;
        c.sensitivity = 1000;
        Evaluate();
        NS_ABORT_MSG_IF(snapshot.disconnected != c.ues || snapshot.delivered != 0,
                        "Outage test failed");
        c.sensitivity = oldSensitivity;
        Evaluate();
        const double configuredWakeDelay = c.wakeDelay;
        c.wakeDelay = 0; // Isolate instantaneous action checks; CTest covers scheduled boot energy.
        ApplyAction(1);
        NS_ABORT_MSG_IF(on[1] != 1 || on[0] != 1 || !std::isfinite(snapshot.power),
                        "Wake action/power test failed");
        ApplyAction(1);
        NS_ABORT_MSG_IF(on[1] != 0, "Sleep action failed");
        lastSwitch[1] = Simulator::Now().GetSeconds();
        NS_ABORT_MSG_IF(c.minSwitchInterval > EPS && CanSwitch(1), "Cooldown eligibility test failed");
        lastSwitch[1] -= c.minSwitchInterval;
        NS_ABORT_MSG_IF(!CanSwitch(1), "Cooldown release test failed");
        // Low-capacity stress and uncongested cases use the same budget assertions.
        c.bandwidth *= 0.001;
        Evaluate();
        c.wakeDelay = configuredWakeDelay;
        std::cout << "Self-tests passed: idle, schema, overload budgets, outage, sleep/wake, power.\n";
    }
}
