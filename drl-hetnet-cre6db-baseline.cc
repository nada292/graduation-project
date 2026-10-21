// Power model
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <string>
#include <limits>
#include <stdexcept>

using namespace ns3;

// ============================================================
// 1. GLOBAL PARAMETERS
// ============================================================

const uint32_t NUM_MBS   = 1;
const uint32_t NUM_SBS   = 40;
const uint32_t NUM_USERS = 100;

const double AREA_X = 600.0;
const double AREA_Y = 600.0;

// Radio resources
const uint32_t NUM_RB = 60;
const double TOTAL_BANDWIDTH_HZ = 15e6;
const double RB_BANDWIDTH_HZ =
    TOTAL_BANDWIDTH_HZ / static_cast<double>(NUM_RB);

// Tx power: treated here as TOTAL BS transmit power.
// Therefore we split it across RBs when computing signal/interference.
const double MBS_TX_POWER_DBM = 44.0;
const double SBS_TX_POWER_DBM = 18.0;

const double NOISE_PSD_DBM_HZ = -174.0;
const double NOISE_FIGURE_DB  = 9.0;

// ------------------------------------------------------------
// ------------------------------------------------------------
// Power model: FIXED-POWER BASELINE
//
// These are simulation assumptions, not verified EARTH
// coefficients from the reference paper.
//
// EARTH model will be implemented separately after selecting
// documented N_TRX, P0, Delta_p and P_sleep parameters.
// ------------------------------------------------------------

const double MBS_POWER_W        = 130.0;
const double SBS_ACTIVE_POWER_W = 56.0;
const double SBS_SLEEP_POWER_W  = 4.3;

// ------------------------------------------------------------
// EARTH-based power model parameters
//
// Reference configuration: Macro and Pico base stations.
// These are external modeling assumptions, not confirmed
// numerical parameters from the reference paper.
//
// IMPORTANT:
// The current simulation uses total BS transmit power.
// ------------------------------------------------------------

// Macro BS
const double EARTH_MBS_N_TRX = 6.0;
const double EARTH_MBS_P0_W = 130.0;
const double EARTH_MBS_DELTA_P = 4.7;

// Small BS: Pico configuration
const double EARTH_SBS_N_TRX = 2.0;
const double EARTH_SBS_P0_W = 6.8;
const double EARTH_SBS_DELTA_P = 4.0;
const double EARTH_SBS_SLEEP_W = 4.3;
// QoS
const double MIN_QOS_RATE_MBPS = 1.0;

// User demand range while ACTIVE.
// This is an explicit simulation assumption.
const double MIN_USER_DEMAND_MBPS = 0.5;
const double MAX_USER_DEMAND_MBPS = 5.0;

// Daily traffic profile
const double MIN_TRAFFIC_LOAD = 0.10;
const double MAX_TRAFFIC_LOAD = 0.90;

const double DAY_HOURS = 24.0;

// Desired traffic peak hour.
// With the formula below, peak occurs at PEAK_HOUR.
const double PEAK_HOUR = 18.0;

// Time resolution
const double STEP_HOURS = 0.25;       // 15 minutes
const uint32_t STEPS_PER_EPISODE =
    static_cast<uint32_t>(DAY_HOURS / STEP_HOURS);

// Dataset
const uint32_t NUM_EPISODES = 50;

// Reward parameters
//
// We use a QoS penalty instead of only a small QoS bonus.
// This strongly discourages sacrificing users merely to save power.
const double POWER_NORMALIZER_W = 2500.0;
const double QOS_VIOLATION_WEIGHT = 5.0;
const double SWITCHING_WEIGHT = 0.02;

// Association threshold.
// A BS weaker than this is considered unsuitable.
// This is a modeling assumption and should be calibrated later.
const double MIN_RX_POWER_DBM = -110.0;

// ============================================================
// 2. DATA STRUCTURES
// ============================================================

struct UserInfo
{
    bool active = false;

    double demandMbps = 0.0;

    // NUM_SBS means MBS.
    // NUM_SBS + 1 means no serving BS.
    uint32_t servingBs = NUM_SBS + 1;

    double distance = 0.0;
    double pathLossDb = 0.0;
    double rxPowerDbm = -200.0;

    uint32_t allocatedRbs = 0;

    double capacityMbps = 0.0;
double sinrDb = 0.0;
double interferenceW = 0.0;
    double deliveredMbps = 0.0;

    bool qosSatisfied = false;
};

struct StepState
{
    double timeHour = 0.0;
    double trafficLoad = 0.0;

    uint32_t activeUsers = 0;

    std::vector<int> sbsState;
    std::vector<double> utilization;
};

struct StepResult
{
    StepState stateBefore;
    std::vector<int> action;
    StepState stateAfter;

    std::vector<UserInfo> users;

    uint32_t qosSatisfiedUsers = 0;
    double qosRatio = 0.0;

    double avgDeliveredMbps = 0.0;
    double minDeliveredMbps = 0.0;

    double totalPowerW = 0.0;

    uint32_t switchingCount = 0;

    double reward = 0.0;
};

// ============================================================
// 3. BASIC MATH
// ============================================================

double DbmToWatt(double dbm)
{
    return std::pow(10.0, dbm / 10.0) / 1000.0;
}

double WattToDbm(double watt)
{
    if (watt <= 0.0)
        return -200.0;

    return 10.0 * std::log10(watt * 1000.0);
}

double DbToLinear(double db)
{
    return std::pow(10.0, db / 10.0);
}

double Clamp(double value, double minValue, double maxValue)
{
    return std::max(minValue, std::min(maxValue, value));
}

double CalculateDistance(Ptr<Node> a, Ptr<Node> b)
{
    Ptr<MobilityModel> ma = a->GetObject<MobilityModel>();
    Ptr<MobilityModel> mb = b->GetObject<MobilityModel>();

    NS_ABORT_MSG_IF(!ma || !mb,
                    "MobilityModel missing from node.");

    return ma->GetDistanceFrom(mb);
}

// ============================================================
// 4. DAILY TRAFFIC MODEL
// ============================================================
//
// Instead of:
//
//      trafficLoad = random(0.1, 1.0)
//
// traffic is now correlated with time.
//
// L(t) = Lmin +
//        (Lmax-Lmin) *
//        [1 - cos(2*pi*(t-peakHour)/24 + pi)] / 2
//
// This is OUR simulation assumption.
// It is intended to reproduce a smooth peak/off-peak pattern.
// ============================================================

double DailyTrafficLoad(double hour)
{
    hour = std::fmod(hour, DAY_HOURS);

    if (hour < 0.0)
        hour += DAY_HOURS;

    // Equivalent cosine formulation with maximum at PEAK_HOUR.
    double phase =
        2.0 * M_PI * (hour - PEAK_HOUR) / DAY_HOURS;

    double normalized =
        (1.0 + std::cos(phase)) / 2.0;

    return MIN_TRAFFIC_LOAD +
           (MAX_TRAFFIC_LOAD - MIN_TRAFFIC_LOAD)
           * normalized;
}

// Convert daily load into probability that a UE is active.
//
// This does NOT mean traffic load == user count.
// It only means busier periods make user activity more likely.
double UserActiveProbability(double trafficLoad)
{
    double normalized =
        (trafficLoad - MIN_TRAFFIC_LOAD) /
        (MAX_TRAFFIC_LOAD - MIN_TRAFFIC_LOAD);

    normalized = Clamp(normalized, 0.0, 1.0);

    // Even at night, some users remain active.
    const double minProbability = 0.10;
    const double maxProbability = 0.90;

    return minProbability +
           normalized * (maxProbability - minProbability);
}

// ============================================================
// 5. PATH LOSS
// ============================================================
//
// The original program used one generic log-distance equation.
//
// Here macro and small-cell path loss are separated.
//
// IMPORTANT:
// These equations should be checked against the exact equations
// and units in the paper/baseline being reproduced.
//
// Distance is converted from metres to km.
// ============================================================

double CalculateMacroPathLoss(double distanceMeters)
{
    double distanceKm =
        std::max(distanceMeters / 1000.0, 0.001);

    return 128.1 +
           37.6 * std::log10(distanceKm);
}

double CalculateSmallCellPathLoss(double distanceMeters)
{
    double distanceKm =
        std::max(distanceMeters / 1000.0, 0.001);

    return 140.7 +
           37.6 * std::log10(distanceKm);
}

// ============================================================
// 6. RECEIVED POWER
// ============================================================

double CalculateRxPowerDbm(
    double txPowerDbm,
    double pathLossDb)
{
    return txPowerDbm - pathLossDb;
}

// ============================================================
// 7. USER ACTIVITY + DEMAND
// ============================================================
//
// Users now have explicit ON/OFF states.
//
// Their probability of being active follows the daily profile,
// but the actual user set remains stochastic.
// ============================================================

void UpdateUsers(
    std::vector<UserInfo>& users,
    double trafficLoad,
    Ptr<UniformRandomVariable> random,
    bool initialize = false)
{
    double pActive =
        UserActiveProbability(trafficLoad);

    for (auto& user : users)
    {
        // Two-state Markov activity process with target stationary
        // active probability pActive.  The old fixed 0.85 persistence
        // and 0.20*pActive arrivals did NOT have pActive as equilibrium.
        // At episode start, draw from the target distribution directly.
        const double refreshProbability = 0.15;
        if (initialize)
        {
            user.active = random->GetValue() < pActive;
        }
        else if (random->GetValue() < refreshProbability)
        {
            user.active = random->GetValue() < pActive;
        }

        if (user.active)
        {
            // Demand is NOT trafficLoad * capacity.
            //
            // Demand represents what the user wants.
            user.demandMbps =
                random->GetValue(
                    MIN_USER_DEMAND_MBPS,
                    MAX_USER_DEMAND_MBPS);
        }
        else
        {
            user.demandMbps = 0.0;
        }

        user.servingBs = NUM_SBS + 1;
        user.allocatedRbs = 0;
        user.capacityMbps = 0.0;
user.sinrDb = 0.0;
user.interferenceW = 0.0;
        user.deliveredMbps = 0.0;
        user.qosSatisfied = false;
    }
}

uint32_t CountActiveUsers(
    const std::vector<UserInfo>& users)
{
    uint32_t count = 0;

    for (const auto& user : users)
        if (user.active)
            count++;

    return count;
}

// ============================================================
// 8. ACTION GENERATION
// ============================================================
//
// This remains an EXPLORATION / DATA-GENERATION policy.
//
// It is NOT the final DQN.
//
// Instead of generating an entirely unrelated 40-bit action,
// we flip a small number of SBS states.
// This makes temporal transitions more realistic and avoids
// huge jumps in configuration.
//
// Later:
//      action = agent.selectAction(state)
// ============================================================

std::vector<int> GenerateExplorationAction(
    const std::vector<int>& currentState,
    Ptr<UniformRandomVariable> random)
{
    std::vector<int> action = currentState;

    // Number of SBSs to toggle this step.
    uint32_t toggles =
        random->GetInteger(0, 3);

    for (uint32_t k = 0; k < toggles; k++)
    {
        uint32_t index =
            random->GetInteger(0, NUM_SBS - 1);

        action[index] =
            1 - action[index];
    }

    // NOTE:
    // All-SBS-off is allowed.
    // The MBS can then serve users.
    return action;
}

// ============================================================
// 9. ASSOCIATION
// ============================================================
//
// Compare:
//      MBS
//      every ACTIVE SBS
//
// and choose the candidate with strongest received power.
//
// This fixes the old behavior where any active SBS always beat
// the MBS regardless of distance/signal.
// ============================================================

uint32_t FindServingBs(
    Ptr<Node> ue,
    Ptr<Node> mbsNode,
    const NodeContainer& sbsNodes,
    const std::vector<int>& sbsState,
    double& selectedDistance,
    double& selectedPathLoss,
    double& selectedRxPower)
{
    // Start with MBS as a candidate.
    double mbsDistance =
        CalculateDistance(ue, mbsNode);

    double mbsPathLoss =
        CalculateMacroPathLoss(mbsDistance);

    double bestRx =
        CalculateRxPowerDbm(
            MBS_TX_POWER_DBM,
            mbsPathLoss);
// Experimental Cell Range Expansion bias.
// Used for association decisions ONLY, not physical signal power.
const double SBS_ASSOCIATION_BIAS_DB = 6.0;

double bestScore = bestRx;
    uint32_t bestBs = NUM_SBS;

    selectedDistance = mbsDistance;
    selectedPathLoss = mbsPathLoss;

    for (uint32_t s = 0; s < NUM_SBS; s++)
    {
        if (sbsState[s] == 0)
            continue;

        double d =
            CalculateDistance(
                ue,
                sbsNodes.Get(s));

        double pl =
            CalculateSmallCellPathLoss(d);

        double rx =
            CalculateRxPowerDbm(
                SBS_TX_POWER_DBM,
                pl);
// A weak SBS is not eligible, even with a positive bias.
if (rx < MIN_RX_POWER_DBM)
    continue;

// Association score is different from physical received power.
double score = rx + SBS_ASSOCIATION_BIAS_DB;

if (score > bestScore)
{
    bestScore = score;

    // Keep the REAL received power for the radio calculations.
    bestRx = rx;
    bestBs = s;

    selectedDistance = d;
    selectedPathLoss = pl;
}

    }

    selectedRxPower = bestRx;

    if (bestRx < MIN_RX_POWER_DBM)
    {
        return NUM_SBS + 1;
    }

    return bestBs;
}

// ============================================================
// 10. RESOURCE ALLOCATION
// ============================================================
//
// Demand-aware integer RB scheduler. Requests are ceil(demand / ratePerRb).
// Under overload, round-robin grants at most 60 RBs and never exceeds a
// user's request. This deterministic snapshot scheduler has no temporal
// fairness guarantee; persistent overload can favor earlier user indices.
void AllocateRbs(std::vector<UserInfo>& users,
                 const std::vector<double>& ratePerRbMbps)
{
    NS_ABORT_MSG_IF(ratePerRbMbps.size() != users.size(), "Rate vector size mismatch");
    std::vector<std::vector<uint32_t>> usersAtBs(NUM_SBS + 1);
    std::vector<uint32_t> requested(users.size(), 0);
    for (uint32_t u = 0; u < users.size(); ++u)
    {
        users[u].allocatedRbs = 0;
        if (!users[u].active || users[u].servingBs > NUM_SBS ||
            users[u].demandMbps <= 0.0)
            continue;
        const double rate = ratePerRbMbps[u];
        // Cap before integer conversion, including a zero-rate link.
        requested[u] = (rate > 0.0 && std::isfinite(rate))
            ? static_cast<uint32_t>(std::min(static_cast<double>(NUM_RB),
                std::ceil(users[u].demandMbps / rate)))
            : NUM_RB;
        usersAtBs[users[u].servingBs].push_back(u);
    }
    for (const auto& indices : usersAtBs)
    {
        uint32_t remaining = NUM_RB;
        bool granted = true;
        while (remaining > 0 && granted)
        {
            granted = false;
            for (uint32_t u : indices)
            {
                if (remaining == 0) break;
                if (users[u].allocatedRbs < requested[u])
                {
                    ++users[u].allocatedRbs;
                    --remaining;
                    granted = true;
                }
            }
        }
    }
}

// Includes MBS at index NUM_SBS for interference; CSV keeps SBS columns only.
std::vector<double> CalculateBsLoads(const std::vector<UserInfo>& users)
{
    std::vector<uint32_t> used(NUM_SBS + 1, 0);
    for (const auto& user : users)
        if (user.active && user.servingBs <= NUM_SBS)
            used[user.servingBs] += user.allocatedRbs;
    std::vector<double> loads(NUM_SBS + 1, 0.0);
    for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
    {
        NS_ABORT_MSG_IF(used[bs] > NUM_RB, "BS RB budget exceeded");
        loads[bs] = static_cast<double>(used[bs]) / NUM_RB;
    }
    return loads;
}
// ============================================================
// 11. UTILIZATION
// ============================================================
//
// Utilization is now:
//
//      used RB / available RB
//
// NOT:
//
//      number of users / number of RB
// ============================================================

std::vector<double> CalculateUtilization(
    const std::vector<UserInfo>& users)
{
    std::vector<uint32_t>
        usedRbs(NUM_SBS, 0);

    for (const auto& user : users)
    {
        if (!user.active)
            continue;

        if (user.servingBs < NUM_SBS)
        {
            usedRbs[user.servingBs] +=
                user.allocatedRbs;
        }
    }

    std::vector<double>
        utilization(NUM_SBS, 0.0);

    for (uint32_t s = 0;
         s < NUM_SBS;
         s++)
    {
        utilization[s] =
            std::min(
                1.0,
                static_cast<double>(usedRbs[s]) /
                static_cast<double>(NUM_RB));
    }

    return utilization;
}

// ============================================================
// 12. NOISE
// ============================================================

double NoisePerRbW()
{
    double noiseDbm =
        NOISE_PSD_DBM_HZ +
        10.0 * std::log10(RB_BANDWIDTH_HZ) +
        NOISE_FIGURE_DB;

    return DbmToWatt(noiseDbm);
}

// ============================================================
// 13. USER RATE
// ============================================================
//
// Total BS Tx power is divided equally across NUM_RB.
//
// Signal and interference are therefore evaluated per RB.
//
// Approximation: without RB indices, each independently and uniformly occupied
// interfering RB overlaps a serving RB with probability usedRBs / NUM_RB.
// Shannon rate uses mean interference, not the mean instantaneous Shannon rate.
// Occupied RB power stays total configured power / NUM_RB; idle RB power is
// not redistributed. Empty BSs create no data interference (pilots omitted).
// ============================================================
double CalculateUserCapacityMbps(
    Ptr<Node> ue,
    const UserInfo& user,
    Ptr<Node> mbsNode,
    const NodeContainer& sbsNodes,
    const std::vector<int>& sbsState,
    const std::vector<double>& bsLoads,
    double* sinrDbOut = nullptr,
    double* interferenceWOut = nullptr)
{
    NS_ABORT_MSG_IF(bsLoads.size() != NUM_SBS + 1, "BS load size mismatch");
    if (user.allocatedRbs == 0)
        return 0.0;

    if (user.servingBs > NUM_SBS)
        return 0.0;

    double servingTotalPowerDbm =
        (user.servingBs < NUM_SBS)
        ? SBS_TX_POWER_DBM
        : MBS_TX_POWER_DBM;

    double servingTotalPowerW =
        DbmToWatt(servingTotalPowerDbm);

    double servingPerRbPowerW =
        servingTotalPowerW /
        static_cast<double>(NUM_RB);

    double signalPerRbW =
        servingPerRbPowerW *
        DbToLinear(-user.pathLossDb);

    double interferencePerRbW = 0.0;

    // MBS interference if SBS serves user.
    if (user.servingBs < NUM_SBS)
    {
        double d =
            CalculateDistance(
                ue,
                mbsNode);

        double pl =
            CalculateMacroPathLoss(d);

        double mbsPerRb =
            DbmToWatt(MBS_TX_POWER_DBM) /
            static_cast<double>(NUM_RB);

        interferencePerRbW +=
            bsLoads[NUM_SBS] * mbsPerRb *
            DbToLinear(-pl);
    }

    // Active SBS interference.
    for (uint32_t s = 0;
         s < NUM_SBS;
         s++)
    {
        if (sbsState[s] == 0)
            continue;

        if (user.servingBs == s)
            continue;

        double d =
            CalculateDistance(
                ue,
                sbsNodes.Get(s));

        double pl =
            CalculateSmallCellPathLoss(d);

        double sbsPerRb =
            DbmToWatt(SBS_TX_POWER_DBM) /
            static_cast<double>(NUM_RB);

        interferencePerRbW +=
            bsLoads[s] * sbsPerRb *
            DbToLinear(-pl);
    }

    double noisePerRbW =
        NoisePerRbW();

    double sinr =
        signalPerRbW /
        (interferencePerRbW +
         noisePerRbW);
NS_ABORT_MSG_IF(
    !std::isfinite(signalPerRbW) ||
    signalPerRbW < 0.0,
    "Invalid signal power");

NS_ABORT_MSG_IF(
    !std::isfinite(interferencePerRbW) ||
    interferencePerRbW < 0.0,
    "Invalid interference power");

NS_ABORT_MSG_IF(
    !std::isfinite(noisePerRbW) ||
    noisePerRbW <= 0.0,
    "Invalid noise power");

NS_ABORT_MSG_IF(
    !std::isfinite(sinr) || sinr < 0.0,
    "Invalid SINR");
// Export SINR and interference for network validation.
if (sinrDbOut != nullptr)
{
    *sinrDbOut = (sinr > 0.0)
        ? 10.0 * std::log10(sinr)
        : -std::numeric_limits<double>::infinity();
}

if (interferenceWOut != nullptr)
{
    *interferenceWOut = interferencePerRbW;
}

    double totalBandwidth =
        user.allocatedRbs *
        RB_BANDWIDTH_HZ;

    double capacityBps =
        totalBandwidth *
        std::log2(1.0 + sinr);

    return capacityBps / 1e6;
}

// Solve the allocation/load coupling within THIS action, never using stale
// previous-step utilization. Start with zero load and synchronously allocate.
// Increasing load lowers per-RB rates, so requests and each BS's total used
// RB count cannot decrease: total = min(sum(requests), NUM_RB).
// Integer totals can increase at most (NUM_SBS+1)*NUM_RB times, hence this
// terminates at a fixed point in at most that many increases plus one check.
// Utilization has meaningful levels 0, 1/60, ..., 1 (not truly continuous).
std::vector<double> ResolveAllocation(
    std::vector<UserInfo>& users, Ptr<Node> mbsNode,
    const NodeContainer& sbsNodes, const NodeContainer& ueNodes,
    const std::vector<int>& sbsState)
{
    std::vector<double> loads(NUM_SBS + 1, 0.0);
    std::vector<double> rates(users.size(), 0.0);
    const uint32_t maxIterations = (NUM_SBS + 1) * NUM_RB + 1;
    for (uint32_t iteration = 0; iteration < maxIterations; ++iteration)
    {
        for (uint32_t u = 0; u < users.size(); ++u)
        {
            rates[u] = 0.0;
            if (!users[u].active || users[u].servingBs > NUM_SBS) continue;
            UserInfo probe = users[u];
            probe.allocatedRbs = 1;
            rates[u] = CalculateUserCapacityMbps(
                ueNodes.Get(u), probe, mbsNode, sbsNodes, sbsState, loads);
        }
        AllocateRbs(users, rates);
        const auto nextLoads = CalculateBsLoads(users);
        if (nextLoads == loads) return nextLoads;
        for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
            NS_ABORT_MSG_IF(nextLoads[bs] < loads[bs], "Non-monotone load iteration");
        loads = nextLoads;
    }
    NS_FATAL_ERROR("Allocation fixed point failed to converge within integer bound");
    return loads;
}
// ============================================================
// 14. SWITCHING COST
// ============================================================

uint32_t CountSwitches(
    const std::vector<int>& before,
    const std::vector<int>& after)
{
    uint32_t count = 0;

    for (uint32_t s = 0;
         s < NUM_SBS;
         s++)
    {
        if (before[s] != after[s])
            count++;
    }

    return count;
}

// ============================================================
// 15. POWER
// ============================================================double CalculateTotalPower(
double CalculateTotalPower(
    const std::vector<int>& sbsState)
{
    NS_ABORT_MSG_IF(
        sbsState.size() != NUM_SBS,
        "Invalid number of SBS states");

    double power = MBS_POWER_W;

    for (int state : sbsState)
    {
        NS_ABORT_MSG_IF(
            state != 0 && state != 1,
            "SBS state must be 0 or 1");

        if (state == 1)
        {
            power += SBS_ACTIVE_POWER_W;
        }
        else
        {
            power += SBS_SLEEP_POWER_W;
        }
    }

    return power;
}

// ============================================================
// EARTH POWER MODEL - separate from fixed-power baseline
// ============================================================

double CalculateEarthPower(
    const std::vector<int>& sbsState)
{
    NS_ABORT_MSG_IF(
        sbsState.size() != NUM_SBS,
        "Invalid number of SBS states");

    // Convert total BS transmit power from dBm to Watts.
    const double mbsTxW = DbmToWatt(MBS_TX_POWER_DBM);
    const double sbsTxW = DbmToWatt(SBS_TX_POWER_DBM);

    // EARTH P0 is defined per transceiver chain.
    // Total transmit power is distributed equally across chains.
    const double mbsPower =
        EARTH_MBS_N_TRX * EARTH_MBS_P0_W
        + EARTH_MBS_DELTA_P * mbsTxW;

    const double sbsActivePower =
        EARTH_SBS_N_TRX * EARTH_SBS_P0_W
        + EARTH_SBS_DELTA_P * sbsTxW;

    double totalPower = mbsPower;

    for (int state : sbsState)
    {
        NS_ABORT_MSG_IF(
            state != 0 && state != 1,
            "SBS state must be 0 or 1");

        if (state == 1)
        {
            totalPower += sbsActivePower;
        }
        else
        {
            totalPower += EARTH_SBS_SLEEP_W;
        }
    }

    return totalPower;
}
// ============================================================
// 16. REWARD
// ============================================================
//
// Reward is normalized:
//
//      energy term       -> roughly 0..1
//      QoS violation     -> 0..1
//      switching penalty -> discourages oscillation
//
// Higher reward is better.
//
// QoS violations receive a strong penalty.
// ============================================================

double CalculateReward(
    double totalPower,
    double qosRatio,
    uint32_t switchingCount)
{
    double normalizedPower =
        totalPower /
        POWER_NORMALIZER_W;

    double qosViolation =
        1.0 - qosRatio;

    double switchingPenalty =
        static_cast<double>(switchingCount) /
        static_cast<double>(NUM_SBS);

    return
        -normalizedPower
        -QOS_VIOLATION_WEIGHT * qosViolation
        -SWITCHING_WEIGHT * switchingPenalty;
}

// ============================================================
// 17. BUILD OBSERVATION
// ============================================================

StepState BuildState(
    double timeHour,
    double trafficLoad,
    const std::vector<UserInfo>& users,
    const std::vector<int>& sbsState,
    const std::vector<double>& utilization)
{
    StepState state;

    state.timeHour = timeHour;
    state.trafficLoad = trafficLoad;
    state.activeUsers =
        CountActiveUsers(users);

    state.sbsState = sbsState;
    state.utilization = utilization;

    return state;
}

// ============================================================
// 18. EXECUTE ACTION
// ============================================================
//
// stateBefore is captured BEFORE applying action.
//
// Then:
//      action is applied
//      users associate
//      RBs allocated
//      throughput calculated
//      reward calculated
//
// This fixes action leakage into s_t.
// ============================================================

StepResult ExecuteAction(
    double timeHour,
    double trafficLoad,
    Ptr<Node> mbsNode,
    const NodeContainer& sbsNodes,
    const NodeContainer& ueNodes,
    std::vector<UserInfo> users,
    const std::vector<int>& oldSbsState,
    const std::vector<double>& oldUtilization,
    const std::vector<int>& action)
{
    StepResult result;

    result.stateBefore =
        BuildState(
            timeHour,
            trafficLoad,
            users,
            oldSbsState,
            oldUtilization);

    result.action = action;

    // --------------------------------------------------------
    // Association AFTER applying action
    // --------------------------------------------------------

    for (uint32_t u = 0;
         u < users.size();
         u++)
    {
        if (!users[u].active)
            continue;

        double distance = 0.0;
        double pathLoss = 0.0;
        double rxPower = -200.0;

        uint32_t serving =
            FindServingBs(
                ueNodes.Get(u),
                mbsNode,
                sbsNodes,
                action,
                distance,
                pathLoss,
                rxPower);

        users[u].servingBs = serving;
        users[u].distance = distance;
        users[u].pathLossDb = pathLoss;
        users[u].rxPowerDbm = rxPower;
    }

    // --------------------------------------------------------
    // RB allocation
    // --------------------------------------------------------

    const std::vector<double> bsLoads = ResolveAllocation(
        users, mbsNode, sbsNodes, ueNodes, action);

    // --------------------------------------------------------
    // Capacity / delivered throughput / QoS
    // --------------------------------------------------------

    uint32_t activeUsers =
        CountActiveUsers(users);

    uint32_t satisfied = 0;

    double totalDelivered = 0.0;

    double minDelivered =
        std::numeric_limits<double>::infinity();

    for (uint32_t u = 0;
         u < users.size();
         u++)
    {
        if (!users[u].active)
            continue;

double capacity =
    CalculateUserCapacityMbps(
        ueNodes.Get(u),
        users[u],
        mbsNode,
        sbsNodes,
        action,
        bsLoads,
        &users[u].sinrDb,
        &users[u].interferenceW);
        users[u].capacityMbps =
            capacity;

        // Demand and capacity are now separate.
        users[u].deliveredMbps =
            std::min(
                users[u].demandMbps,
                capacity);
// Data Rate Validation
NS_ABORT_MSG_IF(
    !std::isfinite(capacity) || capacity < 0.0,
    "Invalid UE capacity");

NS_ABORT_MSG_IF(
    !std::isfinite(users[u].deliveredMbps) ||
    users[u].deliveredMbps < 0.0 ||
    users[u].deliveredMbps > users[u].demandMbps + 1e-9 ||
    users[u].deliveredMbps > capacity + 1e-9,
    "Invalid UE delivered data rate");

NS_ABORT_MSG_IF(
    users[u].allocatedRbs == 0 &&
    users[u].deliveredMbps > 1e-9,
    "UE received data without allocated RBs");

        totalDelivered +=
            users[u].deliveredMbps;

        minDelivered =
            std::min(
                minDelivered,
                users[u].deliveredMbps);

        // QoS requirement:
        //
        // If user demand itself is below MIN_QOS_RATE_MBPS,
        // satisfying the user's entire demand is enough.
        //
        // Otherwise require at least MIN_QOS_RATE_MBPS.
        double required =
            std::min(
                users[u].demandMbps,
                MIN_QOS_RATE_MBPS);

        users[u].qosSatisfied =
            users[u].deliveredMbps + 1e-9
            >= required;

        if (users[u].qosSatisfied)
            satisfied++;
    }

    if (activeUsers == 0)
    {
        minDelivered = 0.0;
    }

    double qosRatio =
        activeUsers > 0
        ? static_cast<double>(satisfied) /
          static_cast<double>(activeUsers)
        : 1.0;

    double avgDelivered =
        activeUsers > 0
        ? totalDelivered /
          static_cast<double>(activeUsers)
        : 0.0;

    std::vector<double> newUtilization =
        CalculateUtilization(users);

    result.stateAfter =
        BuildState(
            timeHour,
            trafficLoad,
            users,
            action,
            newUtilization);

    result.users = users;

    result.qosSatisfiedUsers = satisfied;
    result.qosRatio = qosRatio;

    result.avgDeliveredMbps =
        avgDelivered;

    result.minDeliveredMbps =
        minDelivered;

    result.totalPowerW =
        CalculateTotalPower(action);

// Temporary comparison: Fixed Power vs EARTH Power
const double earthPowerW =
    CalculateEarthPower(action);

std::cout
    << "[POWER CHECK] Fixed="
    << result.totalPowerW
    << " W | EARTH="
    << earthPowerW
    << " W"
    << std::endl;
    result.switchingCount =
        CountSwitches(
            oldSbsState,
            action);

    result.reward =
        CalculateReward(
            result.totalPowerW,
            result.qosRatio,
            result.switchingCount);

    return result;
}

// ============================================================
// 19. CONSOLE OUTPUT (no file I/O)
// ============================================================

// Per-step console observation uses post-action users and allocation.
// Time is simulation HOURS (one step = 15 minutes), not seconds.
void PrintStepSummary(uint32_t episode, uint32_t step, const StepResult& result)
{
    std::vector<uint32_t> used(NUM_SBS + 1, 0);
    double demand = 0.0;
    double delivered = 0.0;
    uint32_t activeSbs = 0;
    uint32_t sbsWithTraffic = 0;
    uint32_t maxSbsUsed = 0;
    uint32_t unmetDemandUsers = 0;
uint32_t mbsConnectedUsers = 0;
uint32_t sbsConnectedUsers = 0;
uint32_t outOfCoverageUsers = 0;
double sinrSumDb = 0.0;
double interferenceSumW = 0.0;
uint32_t measuredUsers = 0;
    for (const auto& user : result.users)
    {
// Validate stored SINR and interference measurements.
if (user.allocatedRbs > 0)
{
    NS_ABORT_MSG_IF(
        !std::isfinite(user.interferenceW) ||
        user.interferenceW < 0.0,
        "Invalid stored UE interference");

    NS_ABORT_MSG_IF(
        !std::isfinite(user.sinrDb) &&
        !(std::isinf(user.sinrDb) && user.sinrDb < 0.0),
        "Invalid stored UE SINR");

if (std::isfinite(user.sinrDb))
{
    sinrSumDb += user.sinrDb;
    interferenceSumW += user.interferenceW;
    ++measuredUsers;
}
}
NS_ABORT_MSG_IF(
    !user.active && user.allocatedRbs != 0,
    "Inactive UE has allocated RBs");

NS_ABORT_MSG_IF(
    user.servingBs > NUM_SBS && user.allocatedRbs != 0,
    "Out-of-coverage UE has allocated RBs");

NS_ABORT_MSG_IF(
    user.active &&
    user.servingBs < NUM_SBS &&
    result.action[user.servingBs] == 0 &&
    user.allocatedRbs != 0,
    "UE allocated RBs on sleeping SBS");
        if (!user.active) continue;
if (user.servingBs == NUM_SBS)
{
    ++mbsConnectedUsers;
}
else if (user.servingBs < NUM_SBS)
{
    ++sbsConnectedUsers;
}
else
{
    ++outOfCoverageUsers;
}
        demand += user.demandMbps;
        delivered += user.deliveredMbps;
        if (user.deliveredMbps + 1e-9 < user.demandMbps) ++unmetDemandUsers;
        if (user.servingBs <= NUM_SBS) used[user.servingBs] += user.allocatedRbs;
    }
NS_ABORT_MSG_IF(
    mbsConnectedUsers + sbsConnectedUsers + outOfCoverageUsers
        != result.stateBefore.activeUsers,
    "Association user counts do not match active users");
    for (uint32_t bs = 0; bs < NUM_SBS; ++bs)
    {
        activeSbs += result.action[bs] == 1;
        sbsWithTraffic += used[bs] > 0;
        maxSbsUsed = std::max(maxSbsUsed, used[bs]);
    }
    std::cout << std::fixed << std::setprecision(3)
              << "Episode=" << episode + 1 << " | Step=" << step
              << " | Time=" << result.stateBefore.timeHour << " h"
              << " | Active UEs=" << result.stateBefore.activeUsers << "/" << NUM_USERS
<< " | MBS UEs=" << mbsConnectedUsers
<< " | SBS UEs=" << sbsConnectedUsers
<< " | Out-of-coverage UEs=" << outOfCoverageUsers
              << " | Demand=" << demand << " Mbps"
              << " | MBS allocated=" << used[NUM_SBS] << "/" << NUM_RB
              << " | MBS utilization=" << 100.0 * used[NUM_SBS] / NUM_RB << "%"
              << " | SBS on=" << activeSbs << "/" << NUM_SBS
              << " | SBS with traffic=" << sbsWithTraffic
              << " | Max SBS allocated=" << maxSbsUsed << "/" << NUM_RB
              << " | Delivered=" << delivered << " Mbps"
              << " | QoS=" << result.qosSatisfiedUsers << "/" << result.stateBefore.activeUsers
              << " (" << result.qosRatio * 100.0 << "%)"
              << " | Demand served=" << (demand > 0.0 ? 100.0 * delivered / demand : 100.0) << "%"
              << " | Unmet demand UEs=" << unmetDemandUsers
              << " | Power=" << result.totalPowerW << " W\n";
std::cout << "[RADIO METRICS] Measured UEs="
          << measuredUsers;

if (measuredUsers > 0)
{
    std::cout
        << " | Avg SINR="
        << std::fixed << std::setprecision(3)
        << sinrSumDb / measuredUsers
        << " dB"
        << " | Avg Interference="
        << std::scientific << std::setprecision(3)
        << interferenceSumW / measuredUsers
        << " W/RB"
        << std::fixed;
}

std::cout << "\n";
}

int main(int argc, char* argv[])
{
    uint32_t episodes = NUM_EPISODES;
    uint64_t seed = 12345;
    std::string mode = "random";

    CommandLine cmd(__FILE__);

    cmd.AddValue(
        "episodes",
        "Number of 24-hour episodes",
        episodes);

    cmd.AddValue(
        "seed",
        "Random seed",
        seed);

    cmd.AddValue("mode", "SBS configuration: random, all-on, or all-off", mode);
    cmd.Parse(argc, argv);
    NS_ABORT_MSG_IF(mode != "random" && mode != "all-on" && mode != "all-off",
                    "Invalid --mode (use random, all-on, or all-off)");

// Controlled SINR mathematical test
{
    const double signalW = 1e-10;
    const double noiseW = NoisePerRbW();

    const double lowInterferenceW = 1e-12;
    const double highInterferenceW = 1e-10;

    const double sinrLowInterference =
        signalW / (lowInterferenceW + noiseW);

    const double sinrHighInterference =
        signalW / (highInterferenceW + noiseW);

    const double bandwidth = 10.0 * RB_BANDWIDTH_HZ;

    const double capacityLowInterference =
        bandwidth * std::log2(1.0 + sinrLowInterference) / 1e6;

    const double capacityHighInterference =
        bandwidth * std::log2(1.0 + sinrHighInterference) / 1e6;

    NS_ABORT_MSG_IF(
        !(sinrLowInterference > sinrHighInterference),
        "SINR did not decrease when interference increased");

    NS_ABORT_MSG_IF(
        !(capacityLowInterference > capacityHighInterference),
        "Capacity did not decrease when interference increased");

    std::cout
        << "[CONTROLLED SINR TEST] Low interference: SINR="
        << sinrLowInterference
        << ", Capacity=" << capacityLowInterference
        << " Mbps | High interference: SINR="
        << sinrHighInterference
        << ", Capacity=" << capacityHighInterference
        << " Mbps | PASSED\n";
}

    // Reproducibility
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(1);

    Ptr<UniformRandomVariable> random =
        CreateObject<UniformRandomVariable>();
Ptr<UniformRandomVariable> actionRandom =
    CreateObject<UniformRandomVariable>();

// Independent random streams for network and actions.
random->SetStream(10);
actionRandom->SetStream(20);

    // --------------------------------------------------------
    // Nodes
    // --------------------------------------------------------

    NodeContainer mbsNodes;
    mbsNodes.Create(NUM_MBS);

    NodeContainer sbsNodes;
    sbsNodes.Create(NUM_SBS);

    NodeContainer ueNodes;
    ueNodes.Create(NUM_USERS);

    // --------------------------------------------------------
    // MBS position
    // --------------------------------------------------------

    MobilityHelper mbsMobility;

    Ptr<ListPositionAllocator>
        mbsAllocator =
        CreateObject<ListPositionAllocator>();

    mbsAllocator->Add(
        Vector(
            AREA_X / 2.0,
            AREA_Y / 2.0,
            0.0));

    mbsMobility.SetPositionAllocator(
        mbsAllocator);

    mbsMobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    mbsMobility.Install(mbsNodes);

    // --------------------------------------------------------
    // SBS positions
    // --------------------------------------------------------

    MobilityHelper sbsMobility;

    Ptr<ListPositionAllocator>
        sbsAllocator =
        CreateObject<ListPositionAllocator>();

    for (uint32_t s = 0;
         s < NUM_SBS;
         s++)
    {
        sbsAllocator->Add(
            Vector(
                random->GetValue(
                    0.0,
                    AREA_X),

                random->GetValue(
                    0.0,
                    AREA_Y),

                0.0));
    }

    sbsMobility.SetPositionAllocator(
        sbsAllocator);

    sbsMobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    sbsMobility.Install(sbsNodes);

    // --------------------------------------------------------
    // UE positions
    //
    // Positions remain fixed during one episode.
    // New positions are generated at the beginning of the next
    // episode.
    //
    // This preserves temporal continuity within a day.
    // --------------------------------------------------------

    MobilityHelper ueMobility;

    Ptr<ListPositionAllocator>
        ueAllocator =
        CreateObject<ListPositionAllocator>();

    for (uint32_t u = 0;
         u < NUM_USERS;
         u++)
    {
        ueAllocator->Add(
            Vector(
                random->GetValue(
                    0.0,
                    AREA_X),

                random->GetValue(
                    0.0,
                    AREA_Y),

                0.0));
    }

    ueMobility.SetPositionAllocator(
        ueAllocator);

    ueMobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    ueMobility.Install(ueNodes);

    std::cout << "===== Dynamic Traffic Over Time (15-minute steps) =====\n";
// --------------------------------------------------------
// CSV DATASET LOGGING
// --------------------------------------------------------

std::string csvFilename =
    "hetnet_" + mode +
    "_seed" + std::to_string(seed) + ".csv";

std::ofstream csvFile(csvFilename);

NS_ABORT_MSG_IF(
    !csvFile.is_open(),
    "Failed to create CSV dataset file");
// CSV Header: current state
csvFile << "Episode,Step,TimeHour,TrafficLoad,ActiveUsers";

for (uint32_t s = 0; s < NUM_SBS; ++s)
    csvFile << ",State_SBS_" << s;

for (uint32_t s = 0; s < NUM_SBS; ++s)
    csvFile << ",Util_SBS_" << s;

// Action selected at this step
for (uint32_t s = 0; s < NUM_SBS; ++s)
    csvFile << ",Action_SBS_" << s;

// Network performance and reward
csvFile
    << ",DemandMbps"
    << ",DeliveredMbps"
    << ",QoSRatio"
    << ",FixedPower_W"
    << ",EarthPower_W"
    << ",Reward"
<< ",AvgSINR_dB"
    << ",AvgInterference_W_per_RB"
    << ",MBS_Utilization"
    << ",UnmetDemandUsers"
    << ",SBSsWithTraffic"
  << ",UsersOnMBS"
    << ",UsersOnSBS"
    << ",UnassociatedUsers";


// True next temporal state
csvFile
    << ",NextTimeHour"
    << ",NextTrafficLoad"
    << ",NextActiveUsers";

for (uint32_t s = 0; s < NUM_SBS; ++s)
    csvFile << ",NextState_SBS_" << s;

for (uint32_t s = 0; s < NUM_SBS; ++s)
    csvFile << ",NextUtil_SBS_" << s;

csvFile << ",Done\n";

std::cout
    << "[CSV] File created: "
    << csvFilename
    << std::endl;

    // --------------------------------------------------------
    // Episodes
    // --------------------------------------------------------

    for (uint32_t episode = 0;
         episode < episodes;
         episode++)
    {
        // New UE geometry per episode.
        for (uint32_t u = 0;
             u < NUM_USERS;
             u++)
        {
            Ptr<MobilityModel> mobility =
                ueNodes.Get(u)
                ->GetObject<MobilityModel>();

            mobility->SetPosition(
                Vector(
                    random->GetValue(
                        0.0,
                        AREA_X),

                    random->GetValue(
                        0.0,
                        AREA_Y),

                    0.0));
        }

        // Start with all SBSs active.
        std::vector<int>
            currentSbsState(
                NUM_SBS,
                1);

        std::vector<double>
            currentUtilization(
                NUM_SBS,
                0.0);

        std::vector<UserInfo>
            users(NUM_USERS);

        // ----------------------------------------------------
        // Initial traffic/user state
        // ----------------------------------------------------

        double initialTraffic =
            DailyTrafficLoad(0.0);

        UpdateUsers(
            users,
            initialTraffic,
            random,
            true);

        // ----------------------------------------------------
        // Time steps
        // ----------------------------------------------------
         // Episode-level power and energy statistics
double sumFixedPowerW = 0.0;
double sumEarthPowerW = 0.0;
        for (uint32_t step = 0;
             step < STEPS_PER_EPISODE;
             step++)
        {
            double timeHour =
                step * STEP_HOURS;

            double trafficLoad =
                DailyTrafficLoad(
                    timeHour);

            // ------------------------------------------------
            // s_t exists NOW.
            //
            // Later this line is replaced by:
            //
            // action = agent.selectAction(s_t)
            // ------------------------------------------------

            std::vector<int> action;
            if (mode == "all-on")
                action.assign(NUM_SBS, 1);
            else if (mode == "all-off")
                action.assign(NUM_SBS, 0);
            else
action = GenerateExplorationAction(currentSbsState, actionRandom);
            StepResult result =
                ExecuteAction(
                    timeHour,
                    trafficLoad,
                    mbsNodes.Get(0),
                    sbsNodes,
                    ueNodes,
                    users,
                    currentSbsState,
                    currentUtilization,
                    action);

            // Network invariants: fail immediately on inconsistent results.
            std::vector<uint32_t> usedRbs(NUM_SBS + 1, 0);
            double demandSum = 0.0;
            double deliveredSum = 0.0;
            for (const auto& user : result.users)
            {
                if (!user.active)
                    continue;
                demandSum += user.demandMbps;
                deliveredSum += user.deliveredMbps;
                NS_ABORT_MSG_IF(user.deliveredMbps < -1e-9 ||
                                user.deliveredMbps > user.demandMbps + 1e-9 ||
                                user.deliveredMbps > user.capacityMbps + 1e-9,
                                "Invalid user delivered rate");
                if (user.servingBs < NUM_SBS)
                    NS_ABORT_MSG_IF(action[user.servingBs] == 0,
                                    "UE associated with sleeping SBS");
                if (user.servingBs <= NUM_SBS)
                    usedRbs[user.servingBs] += user.allocatedRbs;
                else
                    NS_ABORT_MSG_IF(user.allocatedRbs != 0 || user.deliveredMbps > 1e-9,
                                    "Unassociated UE received resources");
            }
            for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
                NS_ABORT_MSG_IF(usedRbs[bs] > NUM_RB, "BS exceeded RB budget");
            NS_ABORT_MSG_IF(deliveredSum > demandSum + 1e-7,
                            "Delivered traffic exceeds demand");
            const double expectedPower = CalculateTotalPower(action);
            NS_ABORT_MSG_IF(std::abs(result.totalPowerW - expectedPower) > 1e-6,
                            "Power calculation inconsistent");

            PrintStepSummary(episode, step, result);
// Accumulate power for episode statistics
sumFixedPowerW += result.totalPowerW;
sumEarthPowerW += CalculateEarthPower(action);
            // The users after action become the continuing
            // users for the next time step.
            users = result.users;

            // SBS configuration after action becomes the
            // next configuration.
            currentSbsState =
                result.stateAfter.sbsState;

            currentUtilization =
                result.stateAfter.utilization;

            // ------------------------------------------------
            // Build TRUE next temporal state.
            //
            // Advance clock first.
            // Then update traffic and user sessions.
            // ------------------------------------------------

            double nextTimeHour =
                std::fmod(
                    timeHour +
                    STEP_HOURS,
                    DAY_HOURS);

            double nextTraffic =
                DailyTrafficLoad(
                    nextTimeHour);

            // Advance user sessions once for the next temporal step.
            std::vector<UserInfo>
                nextUsers = users;

            UpdateUsers(
                nextUsers,
                nextTraffic,
                random);

            // Continue from the updated next user state exactly once.
            users = nextUsers;
// ----------------------------------------------------
// CSV: record one transition per simulation step
// ----------------------------------------------------

const bool done = (step + 1 == STEPS_PER_EPISODE);

// For a normal step, build the next decision state.
// For the final step, use the terminal post-action
// observation; Done=1 means no further action follows.
const StepState nextState =
    done
        ? result.stateAfter
        : BuildState(
              nextTimeHour,
              nextTraffic,
              users,
              currentSbsState,
              currentUtilization);
// Additional evaluation KPIs for this step.
double csvSinrSumDb = 0.0;
double csvInterferenceSumW = 0.0;
uint32_t csvMeasuredUsers = 0;
uint32_t csvUnmetDemandUsers = 0;
uint32_t csvSbsWithTraffic = 0;
uint32_t csvUsersOnMbs = 0;
uint32_t csvUsersOnSbs = 0;
uint32_t csvUnassociatedUsers = 0;

for (const auto& user : result.users)
{
    if (!user.active)
        continue;
   // Count users by serving base station.
    if (user.servingBs == NUM_SBS)
    {
        ++csvUsersOnMbs;
    }
    else if (user.servingBs < NUM_SBS)
    {
        ++csvUsersOnSbs;
    }
    else
    {
        ++csvUnassociatedUsers;
    }

    if (user.deliveredMbps + 1e-9 < user.demandMbps)
        ++csvUnmetDemandUsers;

    if (user.allocatedRbs > 0 && std::isfinite(user.sinrDb))
    {
        csvSinrSumDb += user.sinrDb;
        csvInterferenceSumW += user.interferenceW;
        ++csvMeasuredUsers;
    }
}

for (uint32_t s = 0; s < NUM_SBS; ++s)
{
    if (usedRbs[s] > 0)
        ++csvSbsWithTraffic;
}

const double csvAvgSinrDb =
    csvMeasuredUsers > 0
        ? csvSinrSumDb / csvMeasuredUsers
        : 0.0;

const double csvAvgInterferenceW =
    csvMeasuredUsers > 0
        ? csvInterferenceSumW / csvMeasuredUsers
        : 0.0;

const double csvMbsUtilization =
    static_cast<double>(usedRbs[NUM_SBS]) / NUM_RB;
csvFile << std::setprecision(12);

// Current state
csvFile
    << episode + 1
    << "," << step
    << "," << result.stateBefore.timeHour
    << "," << result.stateBefore.trafficLoad
    << "," << result.stateBefore.activeUsers;

for (int state : result.stateBefore.sbsState)
    csvFile << "," << state;

for (double util : result.stateBefore.utilization)
    csvFile << "," << util;

// Action
for (int state : result.action)
    csvFile << "," << state;

// Network KPIs and reward
csvFile
    << "," << demandSum
    << "," << deliveredSum
    << "," << result.qosRatio
    << "," << result.totalPowerW
    << "," << CalculateEarthPower(action)
    << "," << result.reward
    << "," << csvAvgSinrDb
    << "," << csvAvgInterferenceW
    << "," << csvMbsUtilization
    << "," << csvUnmetDemandUsers
    << "," << csvSbsWithTraffic
  << "," << csvUsersOnMbs
    << "," << csvUsersOnSbs
    << "," << csvUnassociatedUsers;
// Next state
csvFile
    << "," << nextState.timeHour
    << "," << nextState.trafficLoad
    << "," << nextState.activeUsers;

for (int state : nextState.sbsState)
    csvFile << "," << state;

for (double util : nextState.utilization)
    csvFile << "," << util;

// Episode termination
csvFile << "," << (done ? 1 : 0) << "\n";
        }
// Episode-level average power
const double avgFixedPowerW =
    sumFixedPowerW / STEPS_PER_EPISODE;

const double avgEarthPowerW =
    sumEarthPowerW / STEPS_PER_EPISODE;

// Total energy over the episode (Wh)
const double totalFixedEnergyWh =
    sumFixedPowerW * STEP_HOURS;

const double totalEarthEnergyWh =
    sumEarthPowerW * STEP_HOURS;

// Print episode energy statistics
std::cout << std::fixed << std::setprecision(3)
          << "\n[EPISODE ENERGY SUMMARY]\n"
          << "Average Fixed Power = "
          << avgFixedPowerW << " W\n"
          << "Average EARTH Power = "
          << avgEarthPowerW << " W\n"
          << "Total Fixed Energy = "
          << totalFixedEnergyWh << " Wh\n"
          << "Total EARTH Energy = "
          << totalEarthEnergyWh << " Wh\n";
        std::cout
            << "Completed episode "
            << episode + 1
            << " / "
            << episodes
            << std::endl;
    }

    std::cout << "\nSimulation completed. Network invariants passed. No CSV generated.\n"
              << "Steps per episode: " << STEPS_PER_EPISODE << "\n";

    return 0;
}
