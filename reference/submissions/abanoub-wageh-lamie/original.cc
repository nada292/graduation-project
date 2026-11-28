#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <map>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <string>
#include <limits>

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
// Power model
//
// These values remain MODEL PARAMETERS.
// Do not claim that every value is explicitly given by the paper.
// ------------------------------------------------------------
// Aggregate EARTH equation: P_base_total + delta * Pout_total.
// No sector, TRX-count, antenna or radio-topology changes.
// Base/sleep values retained from the selected input as TOTAL-BS assumptions.
// Slopes below are explicit experimental assumptions, not values in the paper.
double macroBaseW=130.0, sbsBaseW=56.0, sbsSleepW=4.3;
double macroDelta=4.7, sbsDelta=4.0;
double CellSupplyPower(uint32_t bs, bool on, double load)
{
    const bool macro=bs==NUM_SBS;
    if (!macro && !on) return sbsSleepW;
    const double maxRfW=std::pow(10.0,(macro?MBS_TX_POWER_DBM:SBS_TX_POWER_DBM)/10.0)/1000.0;
    // Own approximation: average RF output scales with occupied RB fraction.
    const double outputW=std::max(0.0,std::min(1.0,load))*maxRfW;
    return (macro?macroBaseW:sbsBaseW)+(macro?macroDelta:sbsDelta)*outputW;
}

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
    double admittedRateMbps = 0.0; // protected service target within a scheduling snapshot

    // NUM_SBS means MBS.
    // NUM_SBS + 1 means no serving BS.
    uint32_t servingBs = NUM_SBS + 1;

    double distance = 0.0;
    double pathLossDb = 0.0;
    double rxPowerDbm = -200.0;

    uint32_t allocatedRbs = 0;

    double capacityMbps = 0.0;
    double deliveredMbps = 0.0;

    bool qosSatisfied = false;
    int admissionFailure = 0; // 0=accepted/inactive, 1=weak signal, 2=insufficient service
};

struct StepState
{
    double timeHour = 0.0;
    double trafficLoad = 0.0;

    uint32_t activeUsers = 0;

    std::vector<int> sbsState;
    std::vector<double> utilization;
    std::vector<uint32_t> bsUsers; // SBS 0..39, MBS 40
};

struct StepResult
{
    bool qosRecovery = false;
    double referenceAllOnPowerW=0;
    StepState stateBefore;
    std::vector<int> action;
    StepState postActionState; // same time t, after applying action
    StepState nextState; // time t+1, refreshed traffic/users and scheduling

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
// Verified against the supplied paper, Section 3.1 (PDF page 3).
// A 1-metre distance floor is an explicit numerical assumption.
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
    Ptr<UniformRandomVariable> random)
{
    double pActive =
        UserActiveProbability(trafficLoad);

    for (auto& user : users)
    {
        // A simple session-persistence model:
        //
        // Active users have a high probability of remaining active.
        // Inactive users may start a session according to traffic load.

        if (user.active)
        {
            const double stayActiveProbability = 0.85;

            if (random->GetValue() >
                stayActiveProbability)
            {
                user.active = false;
                user.demandMbps = 0.0;
            }
        }
        else
        {
            // Scale arrivals so peak periods generate more sessions.
            double startProbability =
                0.20 * pActive;

            if (random->GetValue() <
                startProbability)
            {
                user.active = true;
            }
        }

        if (user.active)
        {
            // Demand is NOT trafficLoad * capacity.
            //
            // Draw the original requested demand, then floor effective service
            // demand at QoS. E.g. 0.7 becomes 1 Mbps and is FULL at 1 Mbps.
            user.demandMbps =
                std::max(MIN_QOS_RATE_MBPS, random->GetValue(
                    MIN_USER_DEMAND_MBPS,
                    MAX_USER_DEMAND_MBPS));
        }
        else
        {
            user.demandMbps = 0.0;
        }

        user.servingBs = NUM_SBS + 1;
        user.allocatedRbs = 0;
        user.capacityMbps = 0.0;
        user.deliveredMbps = 0.0;
        user.qosSatisfied = false;
        user.admissionFailure = 0;
        user.admittedRateMbps = 0.0;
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
// 8. DETERMINISTIC CELL CONTROL
// ============================================================
// Sleep/wake decisions use observed admitted-user counts and service checks.
// Traffic remains stochastic; cell selection itself does not use random draws.
// This is a heuristic controller, not a trained DQN.

// Cell policy is defined after ExecuteAction; no random toggles.

// ============================================================
// 9. SIGNAL-ONLY BASELINE HELPER (not used by the admission controller)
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

        if (rx > bestRx)
        {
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
                std::ceil((users[u].admittedRateMbps > 0.0 ? users[u].admittedRateMbps : users[u].demandMbps) / rate)))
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

// Includes MBS at index NUM_SBS for interference.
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
    const std::vector<double>& bsLoads)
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

// Greedy admission heuristic, not a globally optimal load-balancing solution.
// Open SBS rank by predicted SINR, received power, then distance. MBS is last.
// Full demand across open SBS is tried first; then SBS minimum; then MBS. Service
// feasibility is checked on every trial by re-solving interference
// and protects the admitted targets of prior users. No fixed UE cap.
// Minimum targets reserve only minimum-needed RBs (integer rounding may deliver
// slightly more). UpgradeSpareResources then attempts full-demand upgrades.
// Rotating the user order between steps avoids always favoring the same IDs;
// this still does not guarantee long-term fairness. Weak/no-service users remain
// active and are reported unserved, not silently removed from the denominator.
void AssociateWithServiceAdmission(
    std::vector<UserInfo>& users, Ptr<Node> mbsNode,
    const NodeContainer& sbsNodes, const NodeContainer& ueNodes,
    const std::vector<int>& states, uint32_t priorityOffset, bool recoverQoS = false)
{
    for (auto& user : users)
    {
        if (recoverQoS && user.active && user.servingBs <= NUM_SBS)
        {
            user.admittedRateMbps = std::min(user.demandMbps, MIN_QOS_RATE_MBPS);
            continue;
        }
        user.servingBs = NUM_SBS + 1;
        user.allocatedRbs = 0;
        user.capacityMbps = user.deliveredMbps = 0;
        user.qosSatisfied = false;
        user.admissionFailure = 0;
        user.admittedRateMbps = 0.0;
    }
    if (recoverQoS) ResolveAllocation(users, mbsNode, sbsNodes, ueNodes, states);
    struct Candidate { uint32_t bs; double distance, loss, rx, sinr; };
    for (uint32_t k = 0; k < users.size(); ++k)
    {
        const uint32_t u = (k + priorityOffset) % users.size();
        if (!users[u].active || users[u].demandMbps <= 0) continue;
        if (recoverQoS && users[u].servingBs <= NUM_SBS) continue;
        std::vector<Candidate> candidates;
        // Ranking uses the current admitted-load snapshot. Each trial then
        // re-solves final loads/SINR and checks every accepted service target.
        const auto rankingLoads = CalculateBsLoads(users);
        for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
        {
            if (bs < NUM_SBS && states[bs] == 0) continue;
            const auto node = bs == NUM_SBS ? mbsNode : sbsNodes.Get(bs);
            const double distance = CalculateDistance(ueNodes.Get(u), node);
            const double loss = bs == NUM_SBS ? CalculateMacroPathLoss(distance)
                                             : CalculateSmallCellPathLoss(distance);
            const double rx = CalculateRxPowerDbm(bs == NUM_SBS ? MBS_TX_POWER_DBM
                                                                              : SBS_TX_POWER_DBM, loss);
            if (rx >= MIN_RX_POWER_DBM)
            {
                auto probe = users[u];
                probe.servingBs = bs;
                probe.pathLossDb = loss;
                probe.allocatedRbs = 1;
                const double rate = CalculateUserCapacityMbps(
                    ueNodes.Get(u), probe, mbsNode, sbsNodes, states, rankingLoads);
                // Invert our Shannon per-RB expression to obtain linear SINR.
                const double sinr = std::exp2(rate * 1e6 / RB_BANDWIDTH_HZ) - 1.0;
                candidates.push_back({bs, distance, loss, rx, sinr});
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate& a, const Candidate& b) {
                             if ((a.bs == NUM_SBS) != (b.bs == NUM_SBS))
                                 return a.bs != NUM_SBS; // macro always behind SBS
                             if (a.sinr != b.sinr) return a.sinr > b.sinr;
                             if (a.rx != b.rx) return a.rx > b.rx;
                             return a.distance < b.distance;
                         });
        users[u].admissionFailure = candidates.empty() ? 1 : 2;
        bool accepted = false;
        // Priority: all open SBS for FULL demand, then SBS for minimum;
        // only then MBS full/minimum. Recovery is minimum-first SBS then MBS.
        // Sleeping SBS are not candidates; waking remains a power-policy action.
        for (uint32_t tier = 0; tier < 2 && !accepted; ++tier)
        {
        for (uint32_t phase = recoverQoS ? 1 : 0; phase < 2 && !accepted; ++phase)
        {
            const double target = phase == 0 ? users[u].demandMbps
                : std::min(users[u].demandMbps, MIN_QOS_RATE_MBPS);
            for (const auto& candidate : candidates)
            {
                if ((candidate.bs == NUM_SBS) != (tier == 1)) continue;
                auto trial = users;
                trial[u].servingBs = candidate.bs;
                trial[u].distance = candidate.distance;
                trial[u].pathLossDb = candidate.loss;
                trial[u].rxPowerDbm = candidate.rx;
                trial[u].admissionFailure = 0;
                trial[u].admittedRateMbps = target;
                const auto loads = ResolveAllocation(trial, mbsNode, sbsNodes, ueNodes, states);
                bool feasible = true;
                for (uint32_t v = 0; v < trial.size(); ++v)
                {
                    if (!trial[v].active || trial[v].servingBs > NUM_SBS) continue;
                    const double capacity = CalculateUserCapacityMbps(
                        ueNodes.Get(v), trial[v], mbsNode, sbsNodes, states, loads);
                    if (capacity + 1e-9 < trial[v].admittedRateMbps)
                    { feasible = false; break; }
                }
                if (feasible) { users = std::move(trial); accepted = true; break; }
            }
        }
        }
    }
}


// After minimum admission, try upgrading existing users with spare resources.
// Every upgrade preserves ALL current targets under the new interference loads.
// Greedy whole-demand upgrades; not an optimal or fully work-conserving scheduler.
void UpgradeSpareResources(std::vector<UserInfo>& users, Ptr<Node> macro,
    const NodeContainer& small, const NodeContainer& ue,
    const std::vector<int>& states, uint32_t priorityOffset)
{
    for (uint32_t k = 0; k < users.size(); ++k)
    {
        uint32_t u = (k + priorityOffset) % users.size();
        if (!users[u].active || users[u].servingBs > NUM_SBS ||
            users[u].admittedRateMbps >= users[u].demandMbps) continue;
        auto trial = users;
        trial[u].admittedRateMbps = trial[u].demandMbps;
        const auto loads = ResolveAllocation(trial, macro, small, ue, states);
        bool feasible = true;
        for (uint32_t v = 0; v < trial.size(); ++v)
        {
            if (!trial[v].active || trial[v].servingBs > NUM_SBS) continue;
            if (CalculateUserCapacityMbps(ue.Get(v), trial[v], macro, small, states, loads)
                + 1e-9 < trial[v].admittedRateMbps) { feasible = false; break; }
        }
        if (feasible) users = std::move(trial);
    }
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
// ============================================================

double CalculateTotalPower(const std::vector<int>& states,const std::vector<UserInfo>& users)
{
    const auto loads=CalculateBsLoads(users);
    double power=CellSupplyPower(NUM_SBS,true,loads[NUM_SBS]);
    for(uint32_t b=0;b<NUM_SBS;++b) power+=CellSupplyPower(b,states[b]==1,loads[b]);
    return power;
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
    state.bsUsers.assign(NUM_SBS + 1, 0);
    for (const auto& user : users)
        if (user.active && user.servingBs <= NUM_SBS)
            ++state.bsUsers[user.servingBs];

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
    const std::vector<int>& action,
    uint32_t priorityOffset = 0, bool recoverQoS = false)
{
    StepResult result;
    result.qosRecovery = recoverQoS;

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

    AssociateWithServiceAdmission(users, mbsNode, sbsNodes, ueNodes, action, priorityOffset, recoverQoS);
    if (recoverQoS) UpgradeSpareResources(users, mbsNode, sbsNodes, ueNodes, action, priorityOffset);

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
                bsLoads);

        users[u].capacityMbps =
            capacity;

        // Demand and capacity are now separate.
        users[u].deliveredMbps =
            std::min(
                users[u].demandMbps,
                capacity);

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

    result.postActionState =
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
        CalculateTotalPower(action,users);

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


uint32_t ServedUsers(const StepResult& result)
{
    uint32_t n = 0;
    for (const auto& user : result.users)
        n += user.active && user.servingBs <= NUM_SBS;
    return n;
}

bool PreservesAdmittedUsers(const StepResult& before, const StepResult& after)
{
    for (uint32_t u = 0; u < before.users.size(); ++u)
        if (before.users[u].active && before.users[u].servingBs <= NUM_SBS &&
            (after.users[u].servingBs > NUM_SBS ||
             after.users[u].deliveredMbps + 1e-9 < std::min(before.users[u].demandMbps, MIN_QOS_RATE_MBPS)))
            return false;
    return true;
}


// Objective hierarchy: retain previous users' QoS, increase served users,
// minimize power, then use spare resources toward demand. Reclaim above-QoS
// service on already-open cells BEFORE waking any cell. Sleeping trials can
// reduce full demand but must preserve QoS and served count. No false guarantee
// that physical resources/coverage suffice for every active user.
StepResult SelectLoadAwareAction(
    const StepResult& baseline, Ptr<Node> macro,
    const NodeContainer& small, const NodeContainer& ue,
    const std::vector<int>& lastChange, uint32_t step, uint32_t sleepUserLimit)
{
    const auto& state = baseline.postActionState;
    auto eligible = [&](uint32_t s) {
        return static_cast<int>(step) - lastChange[s] >= 4;
    };
    auto evaluate = [&](const std::vector<int>& action) {
        auto normal = ExecuteAction(state.timeHour, state.trafficLoad, macro, small, ue,
            baseline.users, state.sbsState, state.utilization, action, step);
        if (ServedUsers(normal) == CountActiveUsers(baseline.users) &&
            PreservesAdmittedUsers(baseline, normal)) return normal;
        auto rescued = ExecuteAction(state.timeHour, state.trafficLoad, macro, small, ue,
            normal.users, state.sbsState, state.utilization, action, step, true);
        if (PreservesAdmittedUsers(baseline, rescued) &&
            ServedUsers(rescued) >= ServedUsers(normal)) return rescued;
        return normal;
    };
    StepResult best = baseline;
    if (ServedUsers(best) < CountActiveUsers(best.users))
    {
        auto rescued = ExecuteAction(state.timeHour, state.trafficLoad, macro, small, ue,
            baseline.users, state.sbsState, state.utilization, state.sbsState, step, true);
        if (PreservesAdmittedUsers(baseline, rescued) && ServedUsers(rescued) > ServedUsers(best))
            best = std::move(rescued);
    }
    // If the current open cells now supply everybody's QoS, skip wake-ups.
    if (ServedUsers(best) < CountActiveUsers(best.users))
    {
        for (uint32_t s = 0; s < NUM_SBS; ++s)
        {
            if (state.sbsState[s] != 0 || !eligible(s)) continue;
            auto action = state.sbsState;
            action[s] = 1;
            auto trial = evaluate(action);
            if (PreservesAdmittedUsers(best, trial) && ServedUsers(trial) > ServedUsers(best))
                best = std::move(trial);
        }
        if (best.action != state.sbsState) return best; // at most one radio change
    }
    std::vector<uint32_t> candidates;
    for (uint32_t s = 0; s < NUM_SBS; ++s)
        if (state.sbsState[s] == 1 && eligible(s) && best.postActionState.bsUsers[s] <= sleepUserLimit)
            candidates.push_back(s);
    std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
        return best.postActionState.bsUsers[a] < best.postActionState.bsUsers[b];
    });
    for (uint32_t s : candidates)
    {
        auto action = state.sbsState;
        action[s] = 0;
        auto trial = evaluate(action);
        if (PreservesAdmittedUsers(best, trial) && ServedUsers(trial) >= ServedUsers(best) &&
            trial.totalPowerW < best.totalPowerW) return trial;
    }
    return best;
}

void ValidateSnapshot(const StepResult& result)
{
    uint32_t admitted = 0;
    for (const auto& user : result.users)
    {
        if (!user.active || user.servingBs > NUM_SBS) continue;
        ++admitted;
        NS_ABORT_MSG_IF(user.servingBs < NUM_SBS && result.action[user.servingBs] == 0,
                        "User attached to sleeping SBS");
        NS_ABORT_MSG_IF(user.admittedRateMbps <= 0.0 ||
                        user.deliveredMbps + 1e-9 < user.admittedRateMbps,
                        "Accepted user does not receive its protected service target");
    }
    NS_ABORT_MSG_IF(std::accumulate(result.postActionState.bsUsers.begin(),
                                    result.postActionState.bsUsers.end(), 0u) != admitted,
                    "Association count mismatch");
    CalculateBsLoads(result.users); // aborts on any BS resource budget violation
}

// ============================================================
// 19. CONSOLE OUTPUT (no file I/O)
// ============================================================

// Per-step console observation uses post-action users and allocation.
// Time is simulation HOURS (one step = 15 minutes), not seconds.
void PrintStepSummary(uint32_t episode, uint32_t step, const StepResult& result)
{
    const auto& post = result.postActionState;
    const uint32_t macro = post.bsUsers[NUM_SBS];
    uint32_t small = 0, weak = 0, capacity = 0, on = 0, changed = 0;
    uint32_t full = 0, minimumOnly = 0;
    double demand = 0, delivered = 0;
    for (uint32_t s = 0; s < NUM_SBS; ++s)
    {
        small += post.bsUsers[s];
        on += result.action[s] == 1;
        changed += result.stateBefore.sbsState[s] != result.action[s];
    }
    for (const auto& user : result.users)
    {
        if (!user.active) continue;
        demand += user.demandMbps;
        delivered += user.deliveredMbps;
        weak += user.admissionFailure == 1;
        capacity += user.admissionFailure == 2;
        if (user.servingBs <= NUM_SBS)
        {
            if (user.deliveredMbps + 1e-9 >= user.demandMbps) ++full;
            else ++minimumOnly;
        }
    }
    const auto loads = CalculateBsLoads(result.users);
    std::cout << std::fixed << std::setprecision(3)
              << "Episode=" << episode + 1 << " Step=" << step << " Time=" << post.timeHour << " h"
              << " | Active=" << post.activeUsers << " | MBS users=" << macro
              << " | SBS users=" << small << " | Unserved=" << post.activeUsers - macro - small
              << " (weak-signal=" << weak << ", service-limit=" << capacity << ")"
              << " | Full-demand=" << full << " | Minimum-only=" << minimumOnly
              << " | Demand=" << demand << " Mbps | Delivered=" << delivered << " Mbps"
              << " | QoS=" << result.qosSatisfiedUsers << '/' << post.activeUsers
              << " | SBS on=" << on << " | Changes=" << changed
              << " | MBS utilization=" << 100 * loads[NUM_SBS] << "%"
              << " | QoS-rebalance=" << (result.qosRecovery ? "YES" : "NO")
              << " | Power=" << result.totalPowerW << " W"
              << " | SavingVsMatchedAllOn=" << (result.referenceAllOnPowerW>0
                   ?100.0*(1.0-result.totalPowerW/result.referenceAllOnPowerW):0) << "%\n";
    std::cout << "  SBS details [id:state/users/usedRBs]:";
    for (uint32_t s = 0; s < NUM_SBS; ++s)
        std::cout << ' ' << s << ':' << (result.action[s] ? "ON" : "OFF")
                  << '/' << post.bsUsers[s] << '/' << std::lround(loads[s] * NUM_RB);
    std::cout << "\n  State: before(t=" << result.stateBefore.timeHour
              << ", users=" << result.stateBefore.activeUsers << ") -> post-action(t="
              << post.timeHour << ", users=" << post.activeUsers << ") -> next(t="
              << result.nextState.timeHour << ", users=" << result.nextState.activeUsers
              << ", MBS=" << result.nextState.bsUsers[NUM_SBS] << ", SBS="
              << std::accumulate(result.nextState.bsUsers.begin(), result.nextState.bsUsers.begin() + NUM_SBS, 0u)
              << ")\n";
}


// Electrical supply power comes from the configured active/sleep model,
// not RF transmit power. Rates are per-step snapshots, not packet measurements.
void PrintCellService(const StepResult& result, bool userDetails)
{
    std::vector<double> demand(NUM_SBS + 1, 0), delivered(NUM_SBS + 1, 0);
    std::vector<uint32_t> full(NUM_SBS + 1, 0), qos(NUM_SBS + 1, 0);
    const auto loads = CalculateBsLoads(result.users);
    for (const auto& user : result.users)
    {
        if (!user.active || user.servingBs > NUM_SBS) continue;
        const auto bs = user.servingBs;
        demand[bs] += user.demandMbps;
        delivered[bs] += user.deliveredMbps;
        full[bs] += user.deliveredMbps + 1e-9 >= user.demandMbps;
        qos[bs] += user.qosSatisfied;
    }
    std::cout << "  CELL | STATE | USERS | RBs/60 | DEMAND_Mbps | DELIVERED_Mbps | AVG_Mbps | QoS_USERS | FULL_USERS | POWER_W | STEP_ENERGY_Wh\n";
    for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
    {
        const bool on = bs == NUM_SBS || result.action[bs] == 1;
        const double power=CellSupplyPower(bs,on,loads[bs]);
        const uint32_t n = result.postActionState.bsUsers[bs];
        std::cout << "  " << (bs == NUM_SBS ? "MBS" : "SBS_" + std::to_string(bs))
                  << " | " << (on ? "ON" : "SLEEP") << " | " << n
                  << " | " << std::lround(loads[bs] * NUM_RB) << "/" << NUM_RB
                  << " | " << demand[bs] << " | " << delivered[bs]
                  << " | " << (n ? delivered[bs] / n : 0)
                  << " | " << qos[bs] << " | " << full[bs]
                  << " | " << power << " | " << power * STEP_HOURS << '\n';
    }
    if (userDetails)
    {
        std::cout << "  USER | CELL | DEMAND_Mbps | DELIVERED_Mbps | TARGET_Mbps | QoS\n";
        for (uint32_t u = 0; u < result.users.size(); ++u)
        {
            const auto& user = result.users[u];
            if (!user.active) continue;
            const std::string cell = user.servingBs > NUM_SBS ? "UNSERVED"
                : (user.servingBs == NUM_SBS ? "MBS" : "SBS_" + std::to_string(user.servingBs));
            std::cout << "  U" << u << " | " << cell << " | " << user.demandMbps
                      << " | " << user.deliveredMbps << " | " << user.admittedRateMbps
                      << " | " << (user.qosSatisfied ? "PASS" : "FAIL") << '\n';
        }
    }
}


// All rows describe the same post-action snapshot at time t.
// One file contains both modes; a repeated run with the same prefix overwrites it.
void WriteCsvSnapshot(std::ostream& steps, std::ostream& cells, std::ostream& people,
                      const std::string& mode, uint64_t seed, uint32_t episode,
                      uint32_t step, const StepResult& r)
{
    const auto loads = CalculateBsLoads(r.users);
    std::vector<uint32_t> count(NUM_SBS+1,0), rb(NUM_SBS+1,0), qos(NUM_SBS+1,0), full(NUM_SBS+1,0);
    std::vector<double> demand(NUM_SBS+1,0), delivered(NUM_SBS+1,0);
    uint32_t active=0, served=0, nFull=0;
    double totalDemand=0, totalDelivered=0;
    for (uint32_t u=0; u<r.users.size(); ++u)
    {
        const auto& x=r.users[u];
        const bool attached=x.active && x.servingBs<=NUM_SBS;
        const bool complete=attached && x.deliveredMbps+1e-9>=x.demandMbps;
        const std::string cell=!x.active ? "INACTIVE" : !attached ? "UNSERVED"
            : x.servingBs==NUM_SBS ? "MBS" : "SBS_"+std::to_string(x.servingBs);
        people << mode << ',' << seed << ',' << episode+1 << ',' << step << ',' << r.postActionState.timeHour
               << ',' << u << ',' << x.active << ',' << cell << ',' << (x.active?x.demandMbps:0)
               << ',' << (attached?x.admittedRateMbps:0) << ',' << (attached?x.deliveredMbps:0)
               << ',' << (attached?x.allocatedRbs:0) << ',' << (attached&&x.qosSatisfied)
               << ',' << complete << '\n';
        if (!x.active) continue;
        ++active; totalDemand+=x.demandMbps;
        if (!attached) continue;
        ++served; nFull+=complete; totalDelivered+=x.deliveredMbps;
        const auto b=x.servingBs;
        ++count[b]; rb[b]+=x.allocatedRbs; qos[b]+=x.qosSatisfied; full[b]+=complete;
        demand[b]+=x.demandMbps; delivered[b]+=x.deliveredMbps;
    }
    uint32_t on=0;
    for (uint32_t b=0; b<=NUM_SBS; ++b)
    {
        const bool awake=b==NUM_SBS || r.action[b]==1;
        if (b<NUM_SBS) on+=awake;
        const double power=CellSupplyPower(b,awake,loads[b]);
        cells << mode << ',' << seed << ',' << episode+1 << ',' << step << ',' << r.postActionState.timeHour
              << ',' << (b==NUM_SBS?"MBS":"SBS_"+std::to_string(b)) << ',' << awake << ',' << count[b]
              << ',' << rb[b] << ',' << NUM_RB << ',' << loads[b] << ',' << demand[b]
              << ',' << delivered[b] << ',' << qos[b] << ',' << full[b] << ',' << power
              << ',' << power*STEP_HOURS << '\n';
    }
    steps << mode << ',' << seed << ',' << episode+1 << ',' << step << ',' << r.postActionState.timeHour
          << ',' << active << ',' << served << ',' << active-served << ',' << count[NUM_SBS]
          << ',' << served-count[NUM_SBS] << ',' << on << ',' << NUM_SBS-on
          << ',' << totalDemand << ',' << totalDelivered << ',' << r.qosSatisfiedUsers
          << ',' << nFull << ',' << r.totalPowerW << ',' << r.totalPowerW*STEP_HOURS
          << ',' << r.switchingCount << '\n';
}


const std::vector<std::string> BASE_CSV_COLUMNS = {"row_type","mode","seed","episode","step","time_hour","active_users","served_users","unserved_users","mbs_users","sbs_users","sbs_on","sbs_sleep","demand_mbps","delivered_mbps","qos_users","full_demand_users","network_power_w","step_energy_wh","switching_count","cell","on","users","used_rbs","total_rbs","utilization","power_w","user_id","active","target_mbps","allocated_rbs","qos_pass","full_demand_pass","power_model","macro_base_w","sbs_base_w","sbs_sleep_w","macro_delta","sbs_delta"};

std::vector<std::string> MakeCsvColumns()
{
    auto c=BASE_CSV_COLUMNS;
    for (const auto& name : {"traffic_load_factor","distance_m","path_loss_db","rx_power_dbm",
         "link_bs_id","action_id","reward","done","next_step","qos_recovery"}) c.push_back(name);
    for (const std::string prefix : {"state_","next_"})
    {
        for (const auto& name : {"time_hour","traffic_load_factor","demand_mbps","active_users","priority_offset"})
            c.push_back(prefix+name);
        for (uint32_t b=0; b<=NUM_SBS; ++b)
            for (const auto& name : {"on","utilization","users","demand_mbps","cooldown_steps"})
                c.push_back(prefix+"bs_"+std::to_string(b)+"_"+name);
        for (uint32_t u=0; u<NUM_USERS; ++u)
            for (const auto& name : {"active","demand_mbps"})
                c.push_back(prefix+"user_"+std::to_string(u)+"_"+name);
    }
    return c;
}
const std::vector<std::string> CSV_COLUMNS=MakeCsvColumns();
using CsvRow=std::map<std::string,std::string>;
template<typename T> std::string CsvNumber(T value)
{
    std::ostringstream out; out << std::setprecision(12) << value; return out.str();
}
std::map<std::string,std::string> PowerMetadata()
{
    return {{"power_model","EARTH_AGGREGATE_LOAD_APPROX"},{"macro_base_w",CsvNumber(macroBaseW)},
        {"sbs_base_w",CsvNumber(sbsBaseW)},{"sbs_sleep_w",CsvNumber(sbsSleepW)},
        {"macro_delta",CsvNumber(macroDelta)},{"sbs_delta",CsvNumber(sbsDelta)}};
}
void WriteNamedRow(std::ostream& out, CsvRow row)
{
    for(const auto& item:PowerMetadata()) row.emplace(item);
    for (size_t i=0; i<CSV_COLUMNS.size(); ++i)
    {
        if (i) out << ',';
        const auto found=row.find(CSV_COLUMNS[i]);
        if (found!=row.end()) out << found->second;
    }
    out << '\n';
}
void AddObservation(CsvRow& row, const std::string& prefix, const StepResult& obs,
                    const std::vector<int>& lastChange, uint32_t step)
{
    const auto loads=CalculateBsLoads(obs.users);
    const auto& state=obs.postActionState;
    double demand=0;
    std::vector<double> cellDemand(NUM_SBS+1,0);
    for (uint32_t u=0; u<obs.users.size(); ++u)
    {
        const auto& x=obs.users[u];
        row[prefix+"user_"+std::to_string(u)+"_active"]=CsvNumber(x.active);
        row[prefix+"user_"+std::to_string(u)+"_demand_mbps"]=CsvNumber(x.active?x.demandMbps:0);
        if (!x.active) continue;
        demand+=x.demandMbps;
        if (x.servingBs<=NUM_SBS) cellDemand[x.servingBs]+=x.demandMbps;
    }
    row[prefix+"time_hour"]=CsvNumber(state.timeHour);
    row[prefix+"traffic_load_factor"]=CsvNumber(state.trafficLoad);
    row[prefix+"demand_mbps"]=CsvNumber(demand);
    row[prefix+"active_users"]=CsvNumber(state.activeUsers);
    row[prefix+"priority_offset"]=CsvNumber(step%NUM_USERS);
    for (uint32_t b=0; b<=NUM_SBS; ++b)
    {
        const std::string key=prefix+"bs_"+std::to_string(b)+"_";
        row[key+"on"]=CsvNumber(b==NUM_SBS?1:state.sbsState[b]);
        row[key+"utilization"]=CsvNumber(loads[b]);
        row[key+"users"]=CsvNumber(state.bsUsers[b]);
        row[key+"demand_mbps"]=CsvNumber(cellDemand[b]);
        row[key+"cooldown_steps"]=CsvNumber(b==NUM_SBS?0:std::max(0,4-(static_cast<int>(step)-lastChange[b])));
    }
}
void WriteTransition(std::ostream& out, const std::string& mode, uint64_t seed,
    uint32_t episode, uint32_t step, const StepResult& before, const StepResult& result,
    const StepResult& next, const std::vector<int>& oldChanges, const std::vector<int>& changes)
{
    // Action 0=hold, 1..40=sleep SBS 0..39, 41..80=wake SBS 0..39.
    uint32_t action=0, switches=0;
    for (uint32_t b=0; b<NUM_SBS; ++b)
        if (before.action[b]!=result.action[b])
        { ++switches; action=result.action[b]?1+NUM_SBS+b:1+b; }
    NS_ABORT_MSG_IF(switches>1,"Transition action encoding requires at most one switch");
    CsvRow row{{"row_type","TRANSITION"},{"mode",mode},{"seed",CsvNumber(seed)},
        {"episode",CsvNumber(episode+1)},{"step",CsvNumber(step)},
        {"time_hour",CsvNumber(before.postActionState.timeHour)},
        {"action_id",CsvNumber(action)},{"reward",CsvNumber(result.reward)},
        {"done",CsvNumber(step+1==STEPS_PER_EPISODE)}, {"next_step",CsvNumber(step+1)},
        {"qos_recovery",CsvNumber(result.qosRecovery)}};
    AddObservation(row,"state_",before,oldChanges,step);
    AddObservation(row,"next_",next,changes,step+1);
    WriteNamedRow(out,row);
}
void WriteGeometry(std::ostream& out, const std::string& mode, uint64_t seed,
    uint32_t episode, Ptr<Node> macro, const NodeContainer& small, const NodeContainer& ue)
{
    // Geometry is fixed within an episode. Join on mode, seed, episode, user_id, link_bs_id.
    for (uint32_t u=0; u<NUM_USERS; ++u)
        for (uint32_t b=0; b<=NUM_SBS; ++b)
        {
            const double d=CalculateDistance(ue.Get(u),b==NUM_SBS?macro:small.Get(b));
            const double loss=b==NUM_SBS?CalculateMacroPathLoss(d):CalculateSmallCellPathLoss(d);
            WriteNamedRow(out,{{"row_type","LINK"},{"mode",mode},{"seed",CsvNumber(seed)},
                {"episode",CsvNumber(episode+1)},{"user_id",CsvNumber(u)},
                {"link_bs_id",CsvNumber(b)},{"cell",b==NUM_SBS?"MBS":"SBS_"+std::to_string(b)},
                {"distance_m",CsvNumber(d)},{"path_loss_db",CsvNumber(loss)},
                {"rx_power_dbm",CsvNumber(CalculateRxPowerDbm(b==NUM_SBS?MBS_TX_POWER_DBM:SBS_TX_POWER_DBM,loss))}});
        }
}

std::vector<std::string> SplitCsvFields(const std::string& line)
{
    std::vector<std::string> result;
    std::istringstream input(line);
    std::string field;
    while (std::getline(input,field,',')) result.push_back(field);
    return result;
}
// Filter row_type before aggregating: NETWORK, CELL and USER overlap.
void AppendCsvRows(std::ostream& out, const std::string& type,
                   const std::string& header, const std::string& text)
{
    const auto metadata=PowerMetadata();
    const auto names=SplitCsvFields(header);
    std::istringstream input(text);
    std::string line;
    while (std::getline(input,line))
    {
        const auto values=SplitCsvFields(line);
        NS_ABORT_MSG_IF(names.size()!=values.size(), "CSV column mismatch");
        out << type;
        for (size_t i=1; i<CSV_COLUMNS.size(); ++i)
        {
            out << ',';
            const auto found=std::find(names.begin(),names.end(),CSV_COLUMNS[i]);
            if (found!=names.end()) out << values[found-names.begin()];
            else { auto m=metadata.find(CSV_COLUMNS[i]); if(m!=metadata.end()) out<<m->second; }
        }
        out << '\n';
    }
}

struct EpisodeComparison
{
    double energyWh, activeSteps, qosSteps, fullSteps, delivered;
};
std::vector<EpisodeComparison> comparisonOn, comparisonSaving;
std::vector<double> referenceOnPower;
std::vector<std::vector<std::pair<bool, double>>> referenceTraffic;

int RunScenario(int argc, char* argv[], bool forceAlwaysOn)
{
    uint32_t episodes = 1;
    bool alwaysOn = forceAlwaysOn;
    bool details = false;
    bool userDetails = false;
    uint32_t sleepUserLimit = 2;
    uint64_t seed = 12345;
    std::string csvPrefix = "hetnet_power_equations";

    CommandLine cmd(__FILE__);

    cmd.AddValue(
        "episodes",
        "Number of 24-hour episodes",
        episodes);

    cmd.AddValue(
        "seed",
        "Random seed",
        seed);

    cmd.AddValue("sleepUserLimit", "Maximum admitted users on an SBS considered for sleep", sleepUserLimit);
    cmd.AddValue("details", "Print per-cell service and electrical power every step", details);
    cmd.AddValue("userDetails", "Print demand/delivered/QoS for every active user", userDetails);
    cmd.AddValue("csvPrefix", "Output file prefix (parent directory must exist)", csvPrefix);
    cmd.AddValue("macroBaseW","Assumed TOTAL macro idle-active supply W",macroBaseW);
    cmd.AddValue("sbsBaseW","Assumed TOTAL SBS idle-active supply W",sbsBaseW);
    cmd.AddValue("sbsSleepW","Assumed TOTAL sleeping SBS supply W",sbsSleepW);
    cmd.AddValue("macroDelta","Assumed macro EARTH slope",macroDelta);
    cmd.AddValue("sbsDelta","Assumed SBS EARTH slope",sbsDelta);
    cmd.Parse(argc, argv);
    if(!std::isfinite(macroBaseW)||macroBaseW<=0 || !std::isfinite(sbsBaseW)||sbsBaseW<=0 ||
       !std::isfinite(sbsSleepW)||sbsSleepW<0 || sbsSleepW>=sbsBaseW ||
       !std::isfinite(macroDelta)||macroDelta<0 || !std::isfinite(sbsDelta)||sbsDelta<0)
    { std::cerr<<"Invalid aggregate power parameters\n"; return 1; }
    std::cout<<"POWER: aggregate EARTH; assumed total-base macro="<<macroBaseW
             <<" SBS="<<sbsBaseW<<" sleep="<<sbsSleepW<<" W; slopes="<<macroDelta<<","<<sbsDelta
             <<"; RF output=load*maxRF; original reward retained\n";
    const std::string mode=alwaysOn?"ALWAYS_ON":"POWER_SAVING";
    const std::string csvPath=csvPrefix+".csv";
    std::ofstream csv(csvPath, alwaysOn ? std::ios::out : (std::ios::out|std::ios::app));
    NS_ABORT_MSG_IF(!csv, "Cannot create CSV output file");
    if (alwaysOn)
    {
        for (size_t i=0; i<CSV_COLUMNS.size(); ++i)
            csv << (i ? "," : "") << CSV_COLUMNS[i];
        csv << '\n';
    }

    std::cout << "MODE=" << (alwaysOn ? "ALWAYS_ON" : "POWER_SAVING")
              << " | Seed=" << seed << " | Step=" << STEP_HOURS << " h\n";

    // Reproducibility
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(1);

    Ptr<UniformRandomVariable> random =
        CreateObject<UniformRandomVariable>();
    random->SetStream(0); // Restart the same explicit traffic/geometry RNG stream per mode.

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

        WriteGeometry(csv, mode, seed, episode, mbsNodes.Get(0), sbsNodes, ueNodes);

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
            random);

        double networkEnergyWh = 0.0;
        double activeUserSteps = 0.0, servedUserSteps = 0.0, fullUserSteps = 0.0;
        double sumDelivered = 0.0;
        std::vector<double> cellEnergyWh(NUM_SBS + 1, 0.0);
        std::vector<uint32_t> cellOnSteps(NUM_SBS, 0);
        std::vector<int> lastChange(NUM_SBS, -4);
        StepResult observation = ExecuteAction(0.0, initialTraffic, mbsNodes.Get(0),
            sbsNodes, ueNodes, users, currentSbsState, currentUtilization, currentSbsState, 0);
        ValidateSnapshot(observation);
        users = observation.users;
        currentUtilization = observation.postActionState.utilization;

        // ----------------------------------------------------
        // Time steps
        // ----------------------------------------------------

        for (uint32_t step = 0;
             step < STEPS_PER_EPISODE;
             step++)
        {
            double timeHour =
                step * STEP_HOURS;

            double trafficLoad =
                DailyTrafficLoad(
                    timeHour);

            NS_ABORT_MSG_IF(observation.postActionState.timeHour != timeHour ||
                            std::abs(observation.postActionState.trafficLoad - trafficLoad) > 1e-12,
                            "Current observation does not match current time");
            const auto changesBefore=lastChange;
            StepResult result = observation;
            if (!alwaysOn)
                result = SelectLoadAwareAction(observation, mbsNodes.Get(0),
                    sbsNodes, ueNodes, lastChange, step, sleepUserLimit);
            else if (ServedUsers(result) < CountActiveUsers(result.users))
            {
                auto rescued = ExecuteAction(timeHour, trafficLoad, mbsNodes.Get(0),
                    sbsNodes, ueNodes, result.users, currentSbsState,
                    currentUtilization, currentSbsState, step, true);
                if (PreservesAdmittedUsers(result, rescued) &&
                    ServedUsers(rescued) >= ServedUsers(result)) result = std::move(rescued);
            }
            result.stateBefore = observation.postActionState;
            // Always recompute against the actual current observation, including hold actions.
            result.switchingCount=CountSwitches(observation.action,result.action);
            result.reward=CalculateReward(result.totalPowerW,result.qosRatio,result.switchingCount);
            ValidateSnapshot(result);
            NS_ABORT_MSG_IF(!PreservesAdmittedUsers(observation, result),
                            "Cell policy violated a previous user QoS floor");
            for (uint32_t s = 0; s < NUM_SBS; ++s)
                if (currentSbsState[s] != result.action[s]) lastChange[s] = step;
            users = result.users;
            currentSbsState = result.action;
            currentUtilization = result.postActionState.utilization;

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

            // Refresh association/allocation under the SAME cell configuration
            // after advancing sessions once. No policy decision occurs here.
            // This exact observation is reused at the following iteration.
            StepResult nextObservation = ExecuteAction(nextTimeHour, nextTraffic,
                mbsNodes.Get(0), sbsNodes, ueNodes, nextUsers,
                currentSbsState, currentUtilization, currentSbsState, step + 1);
            ValidateSnapshot(nextObservation);
            result.nextState = nextObservation.postActionState;
            NS_ABORT_MSG_IF(result.nextState.timeHour != nextTimeHour,
                            "Next observation time mismatch");
            std::vector<std::pair<bool, double>> traffic;
            for (const auto& user : result.users)
                traffic.push_back({user.active, user.demandMbps});
            const uint32_t index = episode * STEPS_PER_EPISODE + step;
            if (alwaysOn) referenceTraffic.push_back(std::move(traffic));
            else NS_ABORT_MSG_IF(index >= referenceTraffic.size() || traffic != referenceTraffic[index],
                                 "Comparison traffic is not identical between modes");
            if(alwaysOn) referenceOnPower.push_back(result.totalPowerW);
            result.referenceAllOnPowerW=referenceOnPower.at(index);
            if (details || userDetails) PrintStepSummary(episode, step, result);
            if (details || userDetails) PrintCellService(result, userDetails);
            WriteTransition(csv,mode,seed,episode,step,observation,result,nextObservation,changesBefore,lastChange);
            std::ostringstream stepCsv, cellCsv, userCsv;
            stepCsv << std::setprecision(12);
            cellCsv << std::setprecision(12);
            userCsv << std::setprecision(12);
            WriteCsvSnapshot(stepCsv, cellCsv, userCsv, mode, seed, episode, step, result);
            AppendCsvRows(csv, "NETWORK", "mode,seed,episode,step,time_hour,active_users,served_users,unserved_users,mbs_users,sbs_users,sbs_on,sbs_sleep,demand_mbps,delivered_mbps,qos_users,full_demand_users,network_power_w,step_energy_wh,switching_count", stepCsv.str());
            AppendCsvRows(csv, "CELL", "mode,seed,episode,step,time_hour,cell,on,users,used_rbs,total_rbs,utilization,demand_mbps,delivered_mbps,qos_users,full_demand_users,power_w,step_energy_wh", cellCsv.str());
            AppendCsvRows(csv, "USER", "mode,seed,episode,step,time_hour,user_id,active,cell,demand_mbps,target_mbps,delivered_mbps,allocated_rbs,qos_pass,full_demand_pass", userCsv.str());

            networkEnergyWh += result.totalPowerW * STEP_HOURS;
            activeUserSteps += result.postActionState.activeUsers;
            servedUserSteps += result.qosSatisfiedUsers;
            for (const auto& user : result.users)
            {
                if (!user.active) continue;
                sumDelivered += user.deliveredMbps;
                fullUserSteps += user.servingBs <= NUM_SBS &&
                    user.deliveredMbps + 1e-9 >= user.demandMbps;
            }
            for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
            {
                const auto loads=CalculateBsLoads(result.users);
                const double power=CellSupplyPower(bs,bs==NUM_SBS || result.action[bs],loads[bs]);
                cellEnergyWh[bs] += power * STEP_HOURS;
                if (bs < NUM_SBS) cellOnSteps[bs] += result.action[bs] == 1;
            }
            observation = std::move(nextObservation);
            users = observation.users;
            currentUtilization = observation.postActionState.utilization;
        }

        (alwaysOn ? comparisonOn : comparisonSaving).push_back(
            {networkEnergyWh, activeUserSteps, servedUserSteps, fullUserSteps, sumDelivered});
        const double allOnPower=comparisonOn.at(episode).energyWh/DAY_HOURS;
        NS_ABORT_MSG_IF(std::abs(std::accumulate(cellEnergyWh.begin(), cellEnergyWh.end(), 0.0)
                                - networkEnergyWh) > 1e-6, "Cell/network energy mismatch");
        std::cout << "===== EPISODE SUMMARY " << episode + 1 << " =====\n"
                  << "Mode=" << (alwaysOn ? "ALWAYS_ON" : "POWER_SAVING")
                  << " | AverageNetworkPower=" << networkEnergyWh / DAY_HOURS << " W"
                  << " | TotalNetworkEnergy=" << networkEnergyWh / 1000 << " kWh"
                  << " | AllOnPower=" << allOnPower << " W"
                  << " | AllOnEnergy=" << allOnPower * DAY_HOURS / 1000 << " kWh"
                  << " | EnergySaving=" << 100 * (1 - networkEnergyWh / (allOnPower * DAY_HOURS)) << "%\n"
                  << "AverageActiveUsers=" << activeUserSteps / STEPS_PER_EPISODE
                  << " | QoSUserStepRatio=" << (activeUserSteps ? servedUserSteps / activeUserSteps : 1)
                  << " | FullDemandUserStepRatio=" << (activeUserSteps ? fullUserSteps / activeUserSteps : 1)
                  << " | AvgDeliveredPerActiveUser=" << (activeUserSteps ? sumDelivered / activeUserSteps : 0)
                  << " Mbps\n";
        for (uint32_t bs = 0; bs <= NUM_SBS; ++bs)
            std::cout << "CELL_ENERGY " << (bs == NUM_SBS ? "MBS" : "SBS_" + std::to_string(bs))
                      << " | " << cellEnergyWh[bs] << " Wh"
                      << " | AvgPower=" << cellEnergyWh[bs] / DAY_HOURS << " W"
                      << " | OnSteps=" << (bs == NUM_SBS ? STEPS_PER_EPISODE : cellOnSteps[bs])
                      << "/" << STEPS_PER_EPISODE << '\n';

        std::cout
            << "Completed episode "
            << episode + 1
            << " / "
            << episodes
            << std::endl;
    }

    csv.flush();
    NS_ABORT_MSG_IF(!csv, "CSV write failed");
    std::cout << "\nCSV saved: " << csvPath << "\n";
    std::cout << "\nSimulation completed.\n"
              << "Steps per episode: " << STEPS_PER_EPISODE << "\n";

    Simulator::Destroy();
    return 0;
}


int main(int argc, char* argv[])
{
    std::cout << "ASSOCIATION: SBS full demand -> SBS minimum QoS -> MBS; rank: SINR, RX, distance\n";
    std::cout << "ONE-RUN COMPARISON: ALWAYS_ON followed by POWER_SAVING\n";
    int status = RunScenario(argc, argv, true);
    if (status != 0) return status;
    status = RunScenario(argc, argv, false);
    if (status != 0) return status;
    NS_ABORT_MSG_IF(comparisonOn.size() != comparisonSaving.size(), "Episode count mismatch");
    for (uint32_t e = 0; e < comparisonOn.size(); ++e)
    {
        const auto& a = comparisonOn[e];
        const auto& b = comparisonSaving[e];
        const auto ratio = [](double x, double n) { return n ? 100 * x / n : 100.0; };
        std::cout << std::fixed << std::setprecision(3)
                  << "\n===== FINAL COMPARISON: EPISODE " << e + 1 << " =====\n"
                  << "Metric | ALWAYS_ON | POWER_SAVING\n"
                  << "Average network power (W) | " << a.energyWh / DAY_HOURS << " | " << b.energyWh / DAY_HOURS << '\n'
                  << "Total day energy (kWh) | " << a.energyWh / 1000 << " | " << b.energyWh / 1000 << '\n'
                  << "Average active users | " << a.activeSteps / STEPS_PER_EPISODE << " | " << b.activeSteps / STEPS_PER_EPISODE << '\n'
                  << "QoS satisfied user-steps (%) | " << ratio(a.qosSteps, a.activeSteps) << " | " << ratio(b.qosSteps, b.activeSteps) << '\n'
                  << "Full-demand user-steps (%) | " << ratio(a.fullSteps, a.activeSteps) << " | " << ratio(b.fullSteps, b.activeSteps) << '\n'
                  << "Delivered per active user (Mbps) | " << (a.activeSteps ? a.delivered / a.activeSteps : 0)
                  << " | " << (b.activeSteps ? b.delivered / b.activeSteps : 0) << '\n'
                  << "Energy saving (%) | 0.000 | " << (a.energyWh ? 100 * (1 - b.energyWh / a.energyWh) : 0) << '\n'
                  << "TRAFFIC MATCH: PASS (same active user IDs and demands in every step)\n";
    }
    return 0;
}
