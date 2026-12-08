// Test build: fast; supplied scientific model and settings retained.
// Source: include/hetnet/config.hpp
#include <cstdint>
#include <string>
namespace hetnet {
struct HetnetConfig
{
    uint32_t sbs = 40, ues = 150, rbs = 60, episodes = 3, seed = 12345;
    uint64_t run = 1;
    double area = 600, bandwidth = 15e6, duration = 120, dt = 1, warmup = 30;
    double daySeconds = 86400, startHour = 0, meanArrival = 10, session = 5;
    double minDemand = 1, maxDemand = 10, minQos = 1;
    double macroTx = 44, smallTx = 18, sensitivity = -110, noiseFigure = 9;
    double minDistance = 10, shadowSigma = 0;
    // Illustrative EARTH parameters, NOT values supplied by the paper.
    double macroP0 = 130, macroSlope = 4.7, smallP0 = 56, smallSlope = 2.6;
    double sleepPower = 4.3, switchingJ = 5, qosWeight = 5;
    double unmetWeight = 1, minSwitchInterval = 3;
    double wakeDelay = 0, wakePower = 20;
    std::string association = "sinr";
    uint32_t macroTrx = 1, smallTrx = 1;
    std::string policy = "random", prefix = "hetnet", actionFile;
    std::string stateMode = "compact", initialMode = "random", split = "train";
    bool varyHour = true, varyTopology = true;
    bool selfTest = false;
};

}
// Source: include/hetnet/types.hpp
#include <cstdint>
#include <vector>
namespace hetnet {
struct User
{
    double demand = 0, end = 0;
    int serving = -1;
    uint32_t allocated = 0;
    double requested = 0, sinr = 0, capacity = 0, delivered = 0;
    double serviceTarget = 0;
    bool qos = false;
};

struct Snapshot
{
    std::vector<double> requested, utilization, regionalDemand, powerByBs;
    uint32_t active = 0, satisfied = 0, unmet = 0, disconnected = 0;
    uint32_t fullSatisfied = 0;
    double demand = 0, delivered = 0, power = 0, qosRatio = 1;
};

struct Integral
{
    double seconds = 0, energyJ = 0, demandMbit = 0, deliveredMbit = 0;
    double qosSeconds = 0, activeUserSeconds = 0, satisfiedUserSeconds = 0;
    double disconnectedUserSeconds = 0;
    double unmetUserSeconds = 0;
    double fullUserSeconds = 0;
    std::vector<double> bsEnergy, bsDemand, bsDelivered, bsActive, bsSatisfied;
    std::vector<double> ueDemand, ueDelivered, ueActive, ueQos, ueRbs, ueOutage;
};

struct StationStats
{
    uint32_t regionalActive = 0, servedActive = 0, satisfied = 0;
    double demand = 0, delivered = 0, rxSum = 0, remainingSum = 0;
};

}
// Source: include/hetnet/environment.hpp
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <utility>

namespace hetnet {
using namespace ns3;
inline constexpr double PI = 3.14159265358979323846;
inline constexpr double EPS = 1e-9;
inline double Watt(double dbm) { return std::pow(10.0, (dbm - 30.0) / 10.0); }
class Environment
{
    friend struct EnvironmentTest;
  public:
    explicit Environment(HetnetConfig settings) : c(settings) { Validate(); }

    void Run();

  private:
    HetnetConfig c;
    uint32_t steps = 0, episode = 0, step = 0, previousAction = 0, previousSwitches = 0;
    uint32_t previousExecuted = 0;
    bool previousBlocked = false;
    NodeContainer bsNodes, ueNodes;
    std::vector<User> users;
    std::vector<int> on, region;
    std::vector<bool> waking;
    std::vector<double> wakeComplete;
    std::vector<std::vector<double>> loss, gain;
    Ptr<UniformRandomVariable> positionRv, actionRv, scenarioRv, initialRv;
    Ptr<NormalRandomVariable> shadowRv;
    Snapshot snapshot;
    Integral interval;
    double lastTime = 0, powerNormalizer = 1;
    bool pending = false;
    std::vector<uint32_t> scriptedActions;
    std::vector<double> previousObservation;
    std::ofstream observations, transitions, metrics, userLog, bsLog;
    std::ofstream postUsers, postBs, trafficLog, actionLog, episodeLog;
    std::ofstream topologyLog, channelLog, bsIntervalLog, ueIntervalLog;
    std::vector<double> lastSwitch;
    std::vector<uint32_t> sessionIds;
    double episodeHour = 0, episodeEnergy = 0, episodeDelivered = 0;
    double episodeQos = 0, episodeReward = 0;
    uint32_t episodeSwitches = 0;
    double episodeActiveSeconds = 0, episodeSatisfiedSeconds = 0, episodeFullSeconds = 0;
    double episodeDemand = 0;

    void Validate();

    void MakeTopology();

    double Hour(double t) const;

    double ArrivalFactor(double t) const;

    void ScheduleTraffic();

    void Accumulate();

    void StartSession(uint32_t u, double demand, double end);

    void EndSession(uint32_t u);

    std::vector<double> Rates(const std::vector<double>& loads,
        uint32_t onlyUser = std::numeric_limits<uint32_t>::max()) const;

    void Allocate(const std::vector<double>& rates);

    void Evaluate();
    std::pair<std::vector<double>, std::vector<double>> SolveAllocation(
        const std::vector<double>& initialLoads = {});
    void AdmitUsers();
    void AdmitSbsFirst();
    void CompleteWake(uint32_t bs);

    std::vector<std::string> FeatureNames() const;

    std::vector<double> Observe() const;

    uint32_t ChooseAction();

    bool CanSwitch(uint32_t b) const;

    void ApplyAction(uint32_t action);

    void Decision();

    void FinishTransition(const std::vector<double>& next);

    void LogSnapshot(bool afterAction = false);

    std::vector<StationStats> GetStationStats() const;

    void LogTraffic(uint32_t u, int started);

    void LogTopology();

    static void WriteVector(std::ostream& out, const std::vector<double>& values);

    void LoadActions();

    void OpenOutputs();

    void SelfTest();
};

}
// Source: src/environment.cpp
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
// Source: src/topology.cpp
namespace hetnet {
void Environment::MakeTopology()
{
        bsNodes = NodeContainer();
        ueNodes = NodeContainer();
        bsNodes.Create(c.sbs + 1);
        ueNodes.Create(c.ues);
        Ptr<ListPositionAllocator> bp = CreateObject<ListPositionAllocator>();
        bp->Add(Vector(c.area / 2, c.area / 2, 30));
        for (uint32_t s = 0; s < c.sbs; ++s)
            bp->Add(Vector(positionRv->GetValue(0, c.area), positionRv->GetValue(0, c.area), 10));
        MobilityHelper bm;
        bm.SetPositionAllocator(bp);
        bm.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        bm.Install(bsNodes);
        Ptr<ListPositionAllocator> up = CreateObject<ListPositionAllocator>();
        for (uint32_t u = 0; u < c.ues; ++u)
            up->Add(Vector(positionRv->GetValue(0, c.area), positionRv->GetValue(0, c.area), 1.5));
        MobilityHelper um;
        um.SetPositionAllocator(up);
        um.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        um.Install(ueNodes);
        loss.assign(c.ues, std::vector<double>(c.sbs + 1));
        gain = loss;
        region.assign(c.ues, 0);
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            double nearest = std::numeric_limits<double>::infinity();
            for (uint32_t b = 0; b <= c.sbs; ++b)
            {
                double meters = ueNodes.Get(u)->GetObject<MobilityModel>()->GetDistanceFrom(
                    bsNodes.Get(b)->GetObject<MobilityModel>());
                double shadow = c.shadowSigma > 0
                    ? shadowRv->GetValue(0, c.shadowSigma * c.shadowSigma) : 0;
                loss[u][b] = (b == 0 ? 128.1 : 140.7) +
                    37.6 * std::log10(std::max(meters, c.minDistance) / 1000.0) + shadow;
                gain[u][b] = std::pow(10.0, -loss[u][b] / 10.0);
                // Fixed nearest-SBS region, independent of ON/OFF and association.
                if (b > 0 && meters < nearest) { nearest = meters; region[u] = static_cast<int>(b); }
                NS_ABORT_MSG_IF(!std::isfinite(gain[u][b]) || gain[u][b] <= 0,
                                "Invalid channel gain");
            }
        }
    }
}
// Source: src/traffic.cpp
namespace hetnet {
double Environment::Hour(double t) const
{
        double h = std::fmod(episodeHour + (t - c.warmup) * 24 / c.daySeconds, 24.0);
        return h < 0 ? h + 24 : h;
    }

double Environment::ArrivalFactor(double t) const
{
        return 1.0 + 0.8 * std::cos(2 * PI * (Hour(t) - 18.0) / 24.0);
    }

void Environment::ScheduleTraffic()
{
        // Independent per-UE streams; changes of policy do not change offered traffic.
        // Nonhomogeneous Poisson attempted arrivals, rejected if that UE is busy.
        // All event times are generated before the policy runs (exact event timing).
        const double finish = c.warmup + c.duration;
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            auto arrivals = CreateObject<ExponentialRandomVariable>();
            auto accept = CreateObject<UniformRandomVariable>();
            auto demand = CreateObject<UniformRandomVariable>();
            const int64_t stream = 100 + static_cast<int64_t>(episode) * c.ues * 3 + u * 3;
            arrivals->SetStream(stream);
            accept->SetStream(stream + 1);
            demand->SetStream(stream + 2);
            arrivals->SetAttribute("Mean", DoubleValue(c.meanArrival / 1.8));
            double time = 0, busyUntil = -1;
            while (true)
            {
                time += std::max(arrivals->GetValue(), 1e-8);
                if (time > finish) break;
                if (accept->GetValue() > ArrivalFactor(time) / 1.8 || time < busyUntil)
                    continue;
                busyUntil = time + c.session;
                const double request = demand->GetValue(c.minDemand, c.maxDemand);
                Simulator::Schedule(Seconds(time), &Environment::StartSession,
                                    this, u, request, busyUntil);
                if (busyUntil <= finish)
                    Simulator::Schedule(Seconds(busyUntil), &Environment::EndSession, this, u);
            }
        }
    }

void Environment::Accumulate()
{
        const double now = Simulator::Now().GetSeconds();
        const double dt = now - lastTime;
        NS_ABORT_MSG_IF(dt < -EPS, "Time went backwards");
        interval.seconds += dt;
        interval.energyJ += snapshot.power * dt;
        interval.demandMbit += snapshot.demand * dt;
        interval.deliveredMbit += snapshot.delivered * dt;
        interval.qosSeconds += snapshot.qosRatio * dt;
        interval.activeUserSeconds += snapshot.active * dt;
        interval.satisfiedUserSeconds += snapshot.satisfied * dt;
        interval.disconnectedUserSeconds += snapshot.disconnected * dt;
        interval.unmetUserSeconds += snapshot.unmet * dt;
        interval.fullUserSeconds += snapshot.fullSatisfied * dt;
        if (interval.bsEnergy.empty())
        {
            interval.bsEnergy.assign(c.sbs + 1, 0);
            interval.bsDemand = interval.bsDelivered = interval.bsActive = interval.bsSatisfied = interval.bsEnergy;
        }
        const auto stations = GetStationStats();
        if (interval.ueDemand.empty())
        {
            interval.ueDemand.assign(c.ues, 0);
            interval.ueDelivered = interval.ueActive = interval.ueQos = interval.ueRbs = interval.ueOutage = interval.ueDemand;
        }
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            interval.ueDemand[u] += users[u].demand * dt;
            interval.ueDelivered[u] += users[u].delivered * dt;
            interval.ueActive[u] += (users[u].demand > 0 ? dt : 0);
            interval.ueQos[u] += (users[u].qos ? dt : 0);
            interval.ueRbs[u] += users[u].allocated * dt;
            interval.ueOutage[u] += (users[u].demand > 0 && users[u].serving < 0 ? dt : 0);
        }
        for (uint32_t b = 0; b <= c.sbs; ++b)
        {
            interval.bsEnergy[b] += snapshot.powerByBs[b] * dt;
            interval.bsDemand[b] += stations[b].demand * dt;
            interval.bsDelivered[b] += stations[b].delivered * dt;
            interval.bsActive[b] += stations[b].servedActive * dt;
            interval.bsSatisfied[b] += stations[b].satisfied * dt;
        }
        lastTime = now;
    }

void Environment::StartSession(uint32_t u, double demand, double end)
{
        Accumulate();
        NS_ABORT_MSG_IF(users[u].demand > 0, "Overlapping session");
        users[u].demand = demand;
        users[u].end = end;
        ++sessionIds[u];
        LogTraffic(u, 1);
        Evaluate();
    }

void Environment::EndSession(uint32_t u)
{
        Accumulate();
        LogTraffic(u, 0);
        users[u].demand = 0;
        users[u].end = 0;
        Evaluate();
    }
}
// Source: src/radio.cpp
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
// Source: src/admission.cpp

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
// Source: src/observations.cpp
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
// Source: src/control.cpp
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
// Source: src/logging.cpp
namespace hetnet {
void Environment::LogSnapshot(bool afterAction)
{
        const double time = Simulator::Now().GetSeconds();
        auto& userOut = afterAction ? postUsers : userLog;
        auto& bsOut = afterAction ? postBs : bsLog;
        const auto stations = GetStationStats();
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            const auto& x = users[u];
            userOut << episode << ',' << step << ',' << time << ',' << u << ',' << x.demand
                    << ',' << x.serving << ',' << x.requested << ',' << x.allocated << ','
                    << x.sinr << ',' << x.capacity << ',' << x.delivered << ',' << x.qos << ','
                    << region[u] << ',' << sessionIds[u] << ','
                    << (x.demand > 0 ? std::max(0.0, x.end - time) : 0) << ','
                    << (x.serving >= 0 ? loss[u][x.serving] : 0) << ','
                    << (x.serving >= 0 ? (x.serving == 0 ? c.macroTx : c.smallTx) - loss[u][x.serving] : -200)
                    << ',' << (x.sinr > 0 ? 10 * std::log10(x.sinr) : -200) << ','
                    << std::max(0.0, x.demand - x.delivered) << ',' << (x.demand > 0 && x.serving < 0)
                    << '\n';
        }
        for (uint32_t b = 0; b <= c.sbs; ++b)
            bsOut << episode << ',' << step << ',' << time << ',' << b << ',' << on[b] << ','
                  << snapshot.requested[b] << ',' << snapshot.utilization[b] * c.rbs << ','
                  << snapshot.requested[b] / c.rbs << ',' << snapshot.utilization[b] << ','
                  << snapshot.regionalDemand[b] << ',' << stations[b].regionalActive << ','
                  << stations[b].servedActive << ',' << stations[b].demand << ',' << stations[b].delivered
                  << ',' << stations[b].satisfied << ',' << snapshot.powerByBs[b] << ','
                  << std::max(0.0, time - lastSwitch[b]) << ',' << waking[b] << ','
                  << (waking[b] ? std::max(0.0, wakeComplete[b] - time) : 0) << '\n';
    }

void Environment::LogTraffic(uint32_t u, int started)
{
        const double now = Simulator::Now().GetSeconds();
        trafficLog << episode << ',' << now << ',' << u << ',' << sessionIds[u] << ','
                   << started << ',' << users[u].demand << ',' << users[u].end << ','
                   << (now >= c.warmup ? 1 : 0) << '\n';
    }

void Environment::LogTopology()
{
        for (uint32_t b = 0; b <= c.sbs; ++b)
        {
            const auto p = bsNodes.Get(b)->GetObject<MobilityModel>()->GetPosition();
            topologyLog << episode << ",bs," << b << ',' << p.x << ',' << p.y << ',' << p.z << '\n';
        }
        for (uint32_t u = 0; u < c.ues; ++u)
        {
            const auto p = ueNodes.Get(u)->GetObject<MobilityModel>()->GetPosition();
            topologyLog << episode << ",ue," << u << ',' << p.x << ',' << p.y << ',' << p.z << '\n';
            for (uint32_t b = 0; b <= c.sbs; ++b)
            {
                const double distance = ueNodes.Get(u)->GetObject<MobilityModel>()->GetDistanceFrom(
                    bsNodes.Get(b)->GetObject<MobilityModel>());
                channelLog << episode << ',' << u << ',' << b << ',' << distance << ','
                           << loss[u][b] << ',' << gain[u][b] << ','
                           << (b == 0 ? c.macroTx : c.smallTx) - loss[u][b] << '\n';
            }
        }
    }

void Environment::WriteVector(std::ostream& out, const std::vector<double>& values)
{
        for (double x : values) out << ',' << x;
    }

void Environment::OpenOutputs()
{
        for (const auto& suffix : {"-observations.csv", "-transitions.csv", "-metrics.csv",
             "-users.csv", "-bs.csv", "-post-users.csv", "-post-bs.csv", "-traffic-events.csv",
             "-actions.csv", "-episodes.csv", "-topology.csv", "-channels.csv",
             "-bs-intervals.csv", "-ue-intervals.csv", "-schema.csv", "-config.txt"})
            NS_ABORT_MSG_IF(std::filesystem::exists(c.prefix + suffix), "Refusing to overwrite output");
        auto open = [&](std::ofstream& out, const std::string& suffix) {
            out.open(c.prefix + suffix);
            NS_ABORT_MSG_IF(!out, "Cannot open output; parent directory must exist");
            out << std::setprecision(17);
        };
        open(observations, "-observations.csv");
        open(transitions, "-transitions.csv");
        open(metrics, "-metrics.csv");
        open(userLog, "-users.csv");
        open(bsLog, "-bs.csv");
        open(postUsers, "-post-users.csv");
        open(postBs, "-post-bs.csv");
        open(trafficLog, "-traffic-events.csv");
        open(actionLog, "-actions.csv");
        open(episodeLog, "-episodes.csv");
        open(topologyLog, "-topology.csv");
        open(channelLog, "-channels.csv");
        open(bsIntervalLog, "-bs-intervals.csv");
        open(ueIntervalLog, "-ue-intervals.csv");
        observations << "episode,step,time_s";
        transitions << "episode,step,action_id,reward,done,terminated,truncated,behavior_probability";
        auto names = FeatureNames();
        for (const auto& name : names) observations << ',' << name;
        for (const auto& name : names) transitions << ",s_" << name;
        for (const auto& name : names) transitions << ",next_" << name;
        observations << '\n'; transitions << '\n';
        metrics << "episode,step,start_s,end_s,action_id,switches,energy_j,switch_energy_j,mean_power_w,"
                   "mean_demand_mbps,mean_delivered_mbps,mean_qos_ratio,mean_active_ues,"
                   "mean_qos_satisfied_ues,mean_disconnected_ues,reward,power_reward,qos_reward,"
                   "mean_unmet_demand_ues,delivery_ratio,unmet_ratio,unmet_reward,executed_action_id,action_blocked,mean_full_demand_satisfied_ues,full_demand_ratio_user_time\n";
        const std::string uh = "episode,step,time_s,ue,demand_mbps,serving_bs,requested_rbs,allocated_rbs,"
                   "sinr_linear,capacity_mbps,delivered_mbps,qos_satisfied,region_bs,session_id,"
                   "session_remaining_s,path_loss_db,rx_power_dbm,sinr_db,unmet_demand_mbps,disconnected\n";
        const std::string bh = "episode,step,time_s,bs,on,requested_rbs,allocated_rbs,requested_load,utilization,"
                 "regional_demand_mbps,regional_active_ues,served_active_ues,served_demand_mbps,"
                 "delivered_mbps,qos_satisfied_ues,power_w,switch_age_s,waking,wake_remaining_s\n";
        userLog << uh; postUsers << uh;
        bsLog << bh; postBs << bh;
        trafficLog << "episode,time_s,ue,session_id,started,demand_mbps,end_s,measured_period\n";
        actionLog << "episode,step,time_s,action_id,old_on,new_on,reassociated_active_ues,switch_energy_j,executed_action_id,action_blocked\n";
        episodeLog << "episode,split,seed,run,start_hour,policy,transitions,energy_j,mean_power_w,"
                      "mean_delivered_mbps,mean_qos_ratio,switches,total_reward,user_time_qos_ratio,full_demand_user_time_ratio,delivery_ratio\n";
        topologyLog << "episode,kind,id,x_m,y_m,z_m\n";
        channelLog << "episode,ue,bs,distance_m,path_loss_db,gain_linear,potential_rx_dbm\n";
        bsIntervalLog << "episode,step,bs,energy_j,mean_power_w,mean_demand_mbps,mean_delivered_mbps,"
                         "mean_served_active_ues,mean_qos_satisfied_ues\n";
        ueIntervalLog << "episode,step,ue,demand_mbit,delivered_mbit,mean_demand_mbps,mean_delivered_mbps,"
                         "active_s,qos_satisfied_s,active_time_qos_ratio,mean_allocated_rbs,outage_s\n";
        std::ofstream schema(c.prefix + "-schema.csv");
        NS_ABORT_MSG_IF(!schema, "Cannot write schema");
        schema << "index,feature_name,state_mode\n";
        for (size_t i = 0; i < names.size(); ++i) schema << i << ',' << names[i] << ',' << c.stateMode << '\n';
        std::ofstream meta(c.prefix + "-config.txt");
        NS_ABORT_MSG_IF(!meta, "Cannot write configuration");
        meta << std::setprecision(17)
             << "model=analytical-load-coupled-not-packet-LTE\nbs0=macro\nactions=0:hold;1..SBS:toggle\n"
             << "terminal=finite-horizon;done disables bootstrap\nallocation=cyclic max-min integer RB\n"
             << "traffic=thinned NHPP attempts;busy attempts rejected;fixed session duration\n"
             << "shadowing=fixed within each topology;independent links\n"
             << "sleep=configurable boot delay;no control-channel interference or handover delay\n"
             << "sbs=" << c.sbs << "\nues=" << c.ues << "\nrbs=" << c.rbs
             << "\nbandwidth_hz=" << c.bandwidth << "\nrb_hz=" << c.bandwidth / c.rbs
             << "\narea_m=" << c.area << "\nmin_distance_m=" << c.minDistance
             << "\nmacro_height_m=30\nsbs_height_m=10\nue_height_m=1.5"
             << "\nmacro_tx_dbm=" << c.macroTx << "\nsmall_tx_dbm=" << c.smallTx
             << "\nnoise_figure_db=" << c.noiseFigure << "\nsensitivity_dbm=" << c.sensitivity
             << "\nshadow_sigma_db=" << c.shadowSigma << "\nseed=" << c.seed << "\nrun=" << c.run
             << "\nepisodes=" << c.episodes << "\nduration_s=" << c.duration << "\ndt_s=" << c.dt
             << "\nwarmup_s=" << c.warmup << "\nday_seconds=" << c.daySeconds
             << "\nstart_hour=" << c.startHour << "\nmean_arrival_s=" << c.meanArrival
             << "\nsession_s=" << c.session << "\nmin_demand_mbps=" << c.minDemand
             << "\nmax_demand_mbps=" << c.maxDemand << "\nmin_qos_mbps=" << c.minQos
             << "\nmacro_p0_w=" << c.macroP0 << "\nmacro_slope=" << c.macroSlope
             << "\nmacro_trx=" << c.macroTrx << "\nsmall_p0_w=" << c.smallP0
             << "\nsmall_slope=" << c.smallSlope << "\nsmall_trx=" << c.smallTrx
             << "\nsleep_w=" << c.sleepPower << "\nswitch_j=" << c.switchingJ
             << "\nwake_delay_s=" << c.wakeDelay << "\nwake_power_w=" << c.wakePower
             << "\nmodel_version=5\nassociation=" << c.association
             << "\nadmission_recovery=" << (c.association == "sbs-first"
                 ? "transactional-QoS-floor-before-macro;whole-demand-upgrades-after-admission" : "disabled")
             << "\nunmet_weight=" << c.unmetWeight << "\nmin_switch_interval_s=" << c.minSwitchInterval
             << "\nblocked_action=record_requested_action_execute_hold_zero_switch_energy"
             << "\nqos_weight=" << c.qosWeight << "\npower_normalizer_w=" << powerNormalizer
             << "\npolicy=" << c.policy << "\naction_file=" << c.actionFile
             << "\ndataset_version=2\nstate_mode=" << c.stateMode << "\ninitial_mode=" << c.initialMode
             << "\nvary_hour=" << c.varyHour << "\nvary_topology=" << c.varyTopology
             << "\nsplit=" << c.split << "\nregion=nearest SBS irrespective of ON/OFF"
             << "\nfeature_count=" << names.size() << '\n';
    }
}
// Source: src/self_test.cpp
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
// Source: src/main.cpp
using namespace hetnet;
using namespace ns3;

int main(int argc, char** argv)
{
    HetnetConfig c;
    CommandLine cmd(__FILE__);
    cmd.AddValue("sbs", "Small cells", c.sbs);
    cmd.AddValue("ues", "Users", c.ues);
    cmd.AddValue("rbs", "Abstract equal-frequency resource units (not LTE PRBs)", c.rbs);
    cmd.AddValue("bandwidth", "Total occupied bandwidth in Hz", c.bandwidth);
    cmd.AddValue("episodes", "Independent finite-horizon episodes", c.episodes);
    cmd.AddValue("duration", "Measured episode seconds; multiple of dt", c.duration);
    cmd.AddValue("dt", "Decision interval seconds", c.dt);
    cmd.AddValue("warmup", "Warmup seconds", c.warmup);
    cmd.AddValue("daySeconds", "Seconds representing a 24-hour traffic cycle", c.daySeconds);
    cmd.AddValue("startHour", "Traffic clock at first decision", c.startHour);
    cmd.AddValue("meanArrival", "Mean attempted arrival spacing at average daily intensity", c.meanArrival);
    cmd.AddValue("session", "Fixed session duration seconds", c.session);
    cmd.AddValue("minDemand", "Minimum session Mbps", c.minDemand);
    cmd.AddValue("maxDemand", "Maximum session Mbps", c.maxDemand);
    cmd.AddValue("minQos", "QoS floor, clipped to user's demand", c.minQos);
    cmd.AddValue("area", "Square area side meters", c.area);
    cmd.AddValue("minDistance", "Minimum model distance meters", c.minDistance);
    cmd.AddValue("shadowSigma", "Fixed per-link shadowing stddev dB; 0 disables", c.shadowSigma);
    cmd.AddValue("macroTx", "Macro total transmit dBm", c.macroTx);
    cmd.AddValue("smallTx", "Small-cell total transmit dBm", c.smallTx);
    cmd.AddValue("sensitivity", "Minimum total received power dBm", c.sensitivity);
    cmd.AddValue("noiseFigure", "Receiver noise figure dB", c.noiseFigure);
    cmd.AddValue("macroP0", "Illustrative macro idle W per chain", c.macroP0);
    cmd.AddValue("macroSlope", "Macro EARTH slope", c.macroSlope);
    cmd.AddValue("macroTrx", "Macro chains", c.macroTrx);
    cmd.AddValue("smallP0", "Illustrative small-cell idle W per chain", c.smallP0);
    cmd.AddValue("smallSlope", "Small-cell EARTH slope", c.smallSlope);
    cmd.AddValue("smallTrx", "Small-cell chains", c.smallTrx);
    cmd.AddValue("sleepPower", "Sleep W per SBS", c.sleepPower);
    cmd.AddValue("switchingJ", "Illustrative energy J per toggle", c.switchingJ);
    cmd.AddValue("wakeDelay", "Boot duration seconds; no service or interference while booting", c.wakeDelay);
    cmd.AddValue("wakePower", "Total supply watts while booting", c.wakePower);
    cmd.AddValue("association", "rx | sinr | admission (small reference) | sbs-first (SINR-ranked full/QoS then macro)", c.association);
    cmd.AddValue("unmetWeight", "Weight of interval unmet-demand fraction (0 disables)", c.unmetWeight);
    cmd.AddValue("minSwitchInterval", "Minimum seconds since prior SBS toggle; blocked requests execute hold", c.minSwitchInterval);
    cmd.AddValue("qosWeight", "Reward weight of mean QoS violation", c.qosWeight);
    cmd.AddValue("seed", "Random seed", c.seed);
    cmd.AddValue("run", "Independent random run", c.run);
    cmd.AddValue("policy", "random|always-on|macro-only|threshold|scripted|stdin", c.policy);
    cmd.AddValue("actionFile", "Whitespace-separated action IDs for scripted policy", c.actionFile);
    cmd.AddValue("prefix", "Output path prefix; existing parent directory", c.prefix);
    cmd.AddValue("selfTest", "Run deterministic invariant tests", c.selfTest);
    cmd.AddValue("stateMode", "compact (SBS aggregates) or full (per-UE channels)", c.stateMode);
    cmd.AddValue("initialMode", "random|on|off (baselines override ON/OFF)", c.initialMode);
    cmd.AddValue("varyHour", "Randomize episode start hour", c.varyHour);
    cmd.AddValue("varyTopology", "Regenerate topology each episode", c.varyTopology);
    cmd.AddValue("split", "Dataset label train|validation|test; use distinct seeds/runs", c.split);
    cmd.Parse(argc, argv);
    Environment env(c);
    env.Run();
    return 0;
}
