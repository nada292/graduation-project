#include "hetnet/environment.hpp"
namespace hetnet {
uint32_t Environment::ChooseAction()
{
        if (c.policy == "random") return actionRv->GetInteger(0, c.sbs);
        if (c.policy == "scripted") return scriptedActions[static_cast<size_t>(episode) * steps + step];
        if (c.policy == "stdin")
        {
            std::cout << std::setprecision(17) << "OBS," << episode << ',' << step;
            WriteVector(std::cout, previousObservation);
            std::cout << std::endl;
            uint32_t action = 0;
            NS_ABORT_MSG_IF(!(std::cin >> action) || action > c.sbs, "Invalid stdin action");
            return action;
        }
        if (c.policy == "always-on" || c.policy == "macro-only") return 0;
        // One flip per decision: wake the sleeping region with most demand first.
        int chosen = -1;
        double most = 0;
        for (uint32_t b = 1; b <= c.sbs; ++b)
            if (!on[b] && CanSwitch(b) && snapshot.regionalDemand[b] > most)
            { chosen = static_cast<int>(b); most = snapshot.regionalDemand[b]; }
        if (chosen >= 0) return static_cast<uint32_t>(chosen);
        for (uint32_t b = 1; b <= c.sbs; ++b)
            if (on[b] && CanSwitch(b) && snapshot.regionalDemand[b] == 0) return b;
        return 0;
    }

bool Environment::CanSwitch(uint32_t b) const
{
        return b == 0 || (!waking[b] &&
            Simulator::Now().GetSeconds() - lastSwitch[b] + EPS >= c.minSwitchInterval);
    }

void Environment::ApplyAction(uint32_t action)
{
        NS_ABORT_MSG_IF(action > c.sbs, "Invalid action ID");
        if (action)
        {
            if (!on[action] && c.wakeDelay > 0)
            {
                waking[action] = true;
                wakeComplete[action] = Simulator::Now().GetSeconds() + c.wakeDelay;
                Simulator::Schedule(Seconds(c.wakeDelay), &Environment::CompleteWake, this, action);
            }
            else on[action] = 1 - on[action];
            lastSwitch[action] = Simulator::Now().GetSeconds();
        }
        Evaluate();
    }

void Environment::Decision()
{
        Accumulate();
        // Pre-scheduled decisions can precede dynamically scheduled boot events at the same time.
        for (uint32_t b = 1; b <= c.sbs; ++b)
            if (waking[b] && wakeComplete[b] <= Simulator::Now().GetSeconds() + EPS) CompleteWake(b);
        if (pending) ++step;
        // Update scheduler rotation BEFORE both next-state and next decision.
        Evaluate();
        const auto observation = Observe();
        observations << episode << ',' << step << ',' << Simulator::Now().GetSeconds();
        WriteVector(observations, observation);
        observations << '\n';
        if (pending) FinishTransition(observation);
        LogSnapshot();
        if (step == steps) { pending = false; return; }
        previousObservation = observation;
        previousAction = ChooseAction();
        previousBlocked = previousAction != 0 && !CanSwitch(previousAction);
        previousExecuted = previousBlocked ? 0 : previousAction;
        previousSwitches = previousExecuted ? 1 : 0;
        interval = Integral{};
        std::vector<int> beforeServing;
        for (const auto& u : users) beforeServing.push_back(u.serving);
        const int oldOn = previousAction ? on[previousAction] : -1;
        ApplyAction(previousExecuted);
        uint32_t reassociated = 0;
        for (uint32_t u = 0; u < c.ues; ++u)
            if (users[u].demand > 0 && users[u].serving != beforeServing[u]) ++reassociated;
        actionLog << episode << ',' << step << ',' << Simulator::Now().GetSeconds()
                  << ',' << previousAction << ',' << oldOn << ','
                  << (previousAction ? on[previousAction] : -1) << ',' << reassociated << ','
                  << previousSwitches * c.switchingJ << ',' << previousExecuted << ',' << previousBlocked << '\n';
        LogSnapshot(true);
        pending = true;
    }

void Environment::FinishTransition(const std::vector<double>& next)
{
        NS_ABORT_MSG_IF(std::abs(interval.seconds - c.dt) > 1e-6,
                        "Transition interval mismatch");
        const double switchingEnergy = previousSwitches * c.switchingJ;
        const double energy = interval.energyJ + switchingEnergy;
        const double meanQos = interval.qosSeconds / c.dt;
        const double unmetRatio = interval.demandMbit > 0
            ? std::max(0.0, 1 - interval.deliveredMbit / interval.demandMbit) : 0;
        const double unmetReward = -c.unmetWeight * unmetRatio;
        const double reward = -energy / (powerNormalizer * c.dt) - c.qosWeight * (1 - meanQos) + unmetReward;
        const double powerReward = -energy / (powerNormalizer * c.dt);
        const double qosReward = -c.qosWeight * (1 - meanQos);
        episodeEnergy += energy;
        episodeDelivered += interval.deliveredMbit;
        episodeQos += interval.qosSeconds;
        episodeReward += reward;
        episodeSwitches += previousSwitches;
        episodeActiveSeconds += interval.activeUserSeconds;
        episodeSatisfiedSeconds += interval.satisfiedUserSeconds;
        episodeFullSeconds += interval.fullUserSeconds;
        episodeDemand += interval.demandMbit;
        NS_ABORT_MSG_IF(!std::isfinite(reward), "Nonfinite reward");
        if (c.policy == "stdin")
        {
            std::cout << std::setprecision(17) << "RESULT," << episode << ',' << step - 1
                      << ',' << reward << ',' << (step == steps ? 1 : 0);
            WriteVector(std::cout, next);
            std::cout << std::endl;
        }
        transitions << episode << ',' << step - 1 << ',' << previousAction << ',' << reward
                    << ',' << (step == steps ? 1 : 0) << ',' << (step == steps ? 1 : 0)
                    << ",0," << (c.policy == "random" ? 1.0 / (c.sbs + 1) : c.policy == "stdin" ? -1.0 : 1.0);
        WriteVector(transitions, previousObservation);
        WriteVector(transitions, next);
        transitions << '\n';
        metrics << episode << ',' << step - 1 << ',' << Simulator::Now().GetSeconds() - c.dt
                << ',' << Simulator::Now().GetSeconds() << ',' << previousAction << ','
                << previousSwitches << ',' << energy << ',' << switchingEnergy << ','
                << energy / c.dt << ',' << interval.demandMbit / c.dt << ','
                << interval.deliveredMbit / c.dt << ',' << meanQos << ','
                << interval.activeUserSeconds / c.dt << ',' << interval.satisfiedUserSeconds / c.dt
                << ',' << interval.disconnectedUserSeconds / c.dt << ',' << reward << ','
                << powerReward << ',' << qosReward << ',' << interval.unmetUserSeconds / c.dt << ','
                << (interval.demandMbit > 0 ? interval.deliveredMbit / interval.demandMbit : 1)
                << ',' << unmetRatio << ',' << unmetReward << ',' << previousExecuted << ',' << previousBlocked
                << ',' << interval.fullUserSeconds / c.dt
                << ',' << (interval.activeUserSeconds ? interval.fullUserSeconds / interval.activeUserSeconds : 1)
                << '\n';
        for (uint32_t b = 0; b <= c.sbs; ++b)
            bsIntervalLog << episode << ',' << step - 1 << ',' << b << ','
                          << interval.bsEnergy[b] << ',' << interval.bsEnergy[b] / c.dt << ','
                          << interval.bsDemand[b] / c.dt << ',' << interval.bsDelivered[b] / c.dt << ','
                          << interval.bsActive[b] / c.dt << ',' << interval.bsSatisfied[b] / c.dt << '\n';
        for (uint32_t u = 0; u < c.ues; ++u)
            ueIntervalLog << episode << ',' << step - 1 << ',' << u << ','
                          << interval.ueDemand[u] << ',' << interval.ueDelivered[u] << ','
                          << interval.ueDemand[u] / c.dt << ',' << interval.ueDelivered[u] / c.dt << ','
                          << interval.ueActive[u] << ',' << interval.ueQos[u] << ','
                          << (interval.ueActive[u] > 0 ? interval.ueQos[u] / interval.ueActive[u] : 1)
                          << ',' << interval.ueRbs[u] / c.dt << ',' << interval.ueOutage[u] << '\n';
    }

void Environment::CompleteWake(uint32_t bs)
{
    if (!waking[bs]) return;
    Accumulate();
    waking[bs] = false;
    on[bs] = 1;
    Evaluate();
}
}
