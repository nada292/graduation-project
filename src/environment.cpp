#include "hetnet/environment.hpp"
namespace hetnet {
void Environment::Run()
{
        RngSeedManager::SetSeed(c.seed);
        RngSeedManager::SetRun(c.run);
        positionRv = CreateObject<UniformRandomVariable>();
        positionRv->SetStream(0);
        shadowRv = CreateObject<NormalRandomVariable>();
        shadowRv->SetStream(1);
        actionRv = CreateObject<UniformRandomVariable>();
        actionRv->SetStream(2);
        scenarioRv = CreateObject<UniformRandomVariable>();
        scenarioRv->SetStream(3);
        initialRv = CreateObject<UniformRandomVariable>();
        initialRv->SetStream(4);
        MakeTopology();
        if (c.selfTest) { SelfTest(); Simulator::Destroy(); return; }
        LoadActions();
        OpenOutputs();
        for (episode = 0; episode < c.episodes; ++episode)
        {
            if (episode > 0 && c.varyTopology) MakeTopology();
            const double sampledHour = scenarioRv->GetValue(0, 24);
            episodeHour = c.varyHour ? sampledHour : c.startHour;
            users.assign(c.ues, User{});
            on.assign(c.sbs + 1, 1); // BS 0 is the always-on macro.
            waking.assign(c.sbs + 1, false);
            wakeComplete.assign(c.sbs + 1, 0);
            lastSwitch.assign(c.sbs + 1, 0);
            sessionIds.assign(c.ues, 0);
            for (uint32_t b = 1; b <= c.sbs; ++b)
            {
                const bool sampledOn = initialRv->GetValue() < 0.5;
                if (c.initialMode == "random") on[b] = sampledOn;
                else if (c.initialMode == "off") on[b] = 0;
            }
            if (c.policy == "always-on") std::fill(on.begin(), on.end(), 1);
            if (c.policy == "macro-only")
                for (uint32_t b = 1; b <= c.sbs; ++b) on[b] = 0;
            step = 0;
            lastTime = 0;
            interval = Integral{};
            pending = false;
            Evaluate();
            LogTopology();
            episodeEnergy = episodeDelivered = episodeQos = episodeReward = 0;
            episodeSwitches = 0;
            episodeActiveSeconds = episodeSatisfiedSeconds = episodeFullSeconds = episodeDemand = 0;
            ScheduleTraffic(); // Traffic events are inserted before observations.
            for (uint32_t k = 0; k <= steps; ++k)
                Simulator::Schedule(Seconds(c.warmup + k * c.dt),
                                    &Environment::Decision, this);
            Simulator::Stop(Seconds(c.warmup + c.duration + 0.01));
            Simulator::Run();
            Simulator::Destroy();
            NS_ABORT_MSG_IF(step != steps, "Wrong transition count");
            episodeLog << episode << ',' << c.split << ',' << c.seed << ',' << c.run
                       << ',' << episodeHour << ',' << c.policy << ',' << steps << ','
                       << episodeEnergy << ',' << episodeEnergy / c.duration << ','
                       << episodeDelivered / c.duration << ',' << episodeQos / c.duration
                       << ',' << episodeSwitches << ',' << episodeReward
                       << ',' << (episodeActiveSeconds ? episodeSatisfiedSeconds / episodeActiveSeconds : 1)
                       << ',' << (episodeActiveSeconds ? episodeFullSeconds / episodeActiveSeconds : 1)
                       << ',' << (episodeDemand ? episodeDelivered / episodeDemand : 1) << '\n';
            std::cout << "Episode " << episode + 1 << "/" << c.episodes
                      << ": " << step << " transitions written\n";
        }
        NS_ABORT_MSG_IF(!observations || !transitions || !metrics || !userLog || !bsLog ||
                        !postUsers || !postBs || !trafficLog || !actionLog || !episodeLog ||
                        !topologyLog || !channelLog || !bsIntervalLog || !ueIntervalLog,
                        "Output write failed");
        std::cout << "Saved dataset with prefix " << c.prefix << " (15 CSV files + config)\n";
    }

void Environment::Validate()
{
        auto positive = [](double x) { return std::isfinite(x) && x > 0; };
        auto nonnegative = [](double x) { return std::isfinite(x) && x >= 0; };
        NS_ABORT_MSG_IF(c.sbs == 0 || c.sbs > 1000 || c.ues == 0 || c.ues > 10000 ||
                        c.rbs == 0 || c.rbs > 1000 || c.episodes == 0 ||
                        c.seed == 0 || c.seed >= 4294944443u, "Invalid integer setting");
        for (double x : {c.area, c.bandwidth, c.duration, c.dt, c.daySeconds,
                         c.meanArrival, c.session, c.minDemand, c.maxDemand,
                         c.minQos, c.minDistance})
            NS_ABORT_MSG_IF(!positive(x), "Expected finite positive setting");
        for (double x : {c.warmup, c.shadowSigma, c.noiseFigure, c.macroP0,
                         c.macroSlope, c.smallP0, c.smallSlope, c.sleepPower,
                         c.switchingJ, c.qosWeight, c.unmetWeight, c.minSwitchInterval,
                         c.wakeDelay, c.wakePower})
            NS_ABORT_MSG_IF(!nonnegative(x), "Expected finite nonnegative setting");
        NS_ABORT_MSG_IF(c.maxDemand < c.minDemand || c.macroTrx == 0 || c.smallTrx == 0 ||
                        !std::isfinite(c.startHour) || !std::isfinite(c.macroTx) ||
                        !std::isfinite(c.smallTx) || !std::isfinite(c.sensitivity),
                        "Invalid radio/power setting");
        const double count = c.duration / c.dt;
        NS_ABORT_MSG_IF(count < 1 || count > 1000000 ||
                        std::abs(count - std::round(count)) > 1e-8,
                        "duration must be an integer multiple of dt");
        steps = static_cast<uint32_t>(std::llround(count));
        NS_ABORT_MSG_IF(c.policy != "random" && c.policy != "always-on" &&
                        c.policy != "macro-only" && c.policy != "threshold" &&
                        c.policy != "scripted" && c.policy != "stdin", "Unknown policy");
        NS_ABORT_MSG_IF(c.association != "rx" && c.association != "sinr" && c.association != "admission" &&
                        c.association != "sbs-first", "association must be rx|sinr|admission|sbs-first");
        NS_ABORT_MSG_IF(c.association == "admission" && (c.sbs > 16 || c.ues > 32),
                        "Protected admission reference requires SBS<=16 and UEs<=32");
        NS_ABORT_MSG_IF(c.prefix.empty(), "Empty output prefix");
        NS_ABORT_MSG_IF(c.stateMode != "compact" && c.stateMode != "full", "Invalid stateMode");
        NS_ABORT_MSG_IF(c.initialMode != "random" && c.initialMode != "on" &&
                        c.initialMode != "off", "Invalid initialMode");
        NS_ABORT_MSG_IF(c.split != "train" && c.split != "validation" && c.split != "test",
                        "split must be train|validation|test");
        // Tx powers are TOTAL radio power: per-chain Pout = total / Ntrx.
        powerNormalizer = c.macroTrx * c.macroP0 + c.macroSlope * Watt(c.macroTx) +
                          c.sbs * (c.smallTrx * c.smallP0 + c.smallSlope * Watt(c.smallTx));
        NS_ABORT_MSG_IF(!positive(powerNormalizer) || !positive(Watt(c.macroTx)) ||
                        !positive(Watt(c.smallTx)), "Invalid maximum power");
        NS_ABORT_MSG_IF(c.sleepPower > c.smallTrx * c.smallP0,
                        "Sleep power should not exceed active idle power");
    }

void Environment::LoadActions()
{
        if (c.policy != "scripted") return;
        std::ifstream in(c.actionFile);
        NS_ABORT_MSG_IF(!in, "Cannot open actionFile");
        uint64_t action;
        while (in >> action)
        {
            NS_ABORT_MSG_IF(action > c.sbs, "Scripted action out of range");
            scriptedActions.push_back(static_cast<uint32_t>(action));
        }
        NS_ABORT_MSG_IF(!in.eof() || scriptedActions.size() != size_t(c.episodes) * steps,
                        "actionFile needs episodes*steps whitespace-separated integer IDs");
    }
}
