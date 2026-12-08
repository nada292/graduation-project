#pragma once
#include "hetnet/config.hpp"
#include "hetnet/types.hpp"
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
