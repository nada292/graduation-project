#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"
#include "ns3/lte-module.h"
#include <cmath>
#include <vector>
#include <functional>
#include <fstream>
#include "hetnet-dqn.h"

using namespace ns3;

double
CalculateDistanceKm(Ptr<Node> node1, Ptr<Node> node2)
{
    Vector pos1 =
        node1->GetObject<MobilityModel>()->GetPosition();

    Vector pos2 =
        node2->GetObject<MobilityModel>()->GetPosition();

    double distanceMeters =
        CalculateDistance(pos1, pos2);

    return distanceMeters / 1000.0;
}

double
CalculateMacroPathLoss(double distanceKm)
{
    return 128.1 + 37.6 * std::log10(distanceKm);
}

double
CalculateSmallCellPathLoss(double distanceKm)
{
    return 140.7 + 37.6 * std::log10(distanceKm);
}

double
DbmToWatt(double dbm)
{
    return std::pow(10.0, (dbm - 30.0) / 10.0);
}

double
WattToDbm(double watt)
{
    return 10.0 * std::log10(watt) + 30.0;
}

int
main(int argc, char* argv[])
{
    bool dynamicSleep = true;
    bool useDqn = false;
    bool evalDqn = false;
    std::string dqnModelPath = "hetnet_dqn_model.txt";
    bool enableLteAttach = false;

    CommandLine cmd;
    cmd.AddValue("dynamicSleep",
                 "Enable traffic-aware SBS sleep",
                 dynamicSleep);
    cmd.AddValue("useDqn", "Enable DQN control", useDqn);
    cmd.AddValue("evalDqn", "Evaluate saved DQN without training", evalDqn);
    cmd.AddValue("dqnModelPath", "DQN model file", dqnModelPath);
    cmd.AddValue("enableLteAttach", "Enable LTE attachment", enableLteAttach);

    // ---------------------------
    // Simulation parameters
    // ---------------------------

    uint32_t numMacro = 1;
    uint32_t numSbs   = 40;

    // Temporary assumption for the first test
    uint32_t numUes   = 150;

    double areaSize = 600.0;

// ---------------------------
// Traffic demand
// ---------------------------

// Dynamic traffic range - implementation assumption
double minTrafficDemandMbps = 1.0;
double maxTrafficDemandMbps = 10.0;

// ---------------------------
// Dynamic traffic parameters
// ---------------------------

// Implementation assumptions.
// The paper requires dynamic traffic,
// but does not specify these exact values.

// Mean time between session arrivals
double meanInterArrivalSeconds = 10.0;

// Temporary fixed session duration
double sessionDurationSeconds = 5.0;

// Traffic observation interval
double trafficTimeStepSeconds = 1.0;

// Temporary simulation duration
double simulationTimeSeconds = 5.0;
cmd.AddValue("simTime", "Simulation duration", simulationTimeSeconds);
cmd.Parse(argc, argv);

// Paper-level RB count used for load calculation
uint32_t paperTotalRbs = 60;

// SBS operating states:
// true  = Active / ON
// false = Sleep / OFF
// Initially all SBSs are ON (Always-ON baseline).
std::vector<bool> sbsIsOn(numSbs, true);

// Experimental SBS association bias.
// Not specified in the paper.
double sbsAssociationBiasDb = 15.0;

    // ---------------------------
    // Reproducibility
    // ---------------------------

    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(1);


    // ---------------------------
    // Create nodes
    // ---------------------------

    NodeContainer macroNodes;
    macroNodes.Create(numMacro);

    NodeContainer sbsNodes;
    sbsNodes.Create(numSbs);

    NodeContainer ueNodes;
    ueNodes.Create(numUes);


    // ---------------------------
    // MBS position
    // ---------------------------

    MobilityHelper macroMobility;

    Ptr<ListPositionAllocator> macroPosition =
        CreateObject<ListPositionAllocator>();

    // Center of 600 x 600 area
    macroPosition->Add(Vector(300.0, 300.0, 30.0));

    macroMobility.SetPositionAllocator(macroPosition);

    macroMobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    macroMobility.Install(macroNodes);


    // ---------------------------
    // SBS positions
    // ---------------------------

    MobilityHelper sbsMobility;

    sbsMobility.SetPositionAllocator(
        "ns3::RandomRectanglePositionAllocator",
        "X",
        StringValue(
            "ns3::UniformRandomVariable[Min=0.0|Max=600.0]"),
        "Y",
        StringValue(
            "ns3::UniformRandomVariable[Min=0.0|Max=600.0]")
    );

    sbsMobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    sbsMobility.Install(sbsNodes);


    // ---------------------------
    // UE positions
    // ---------------------------

    MobilityHelper ueMobility;

    ueMobility.SetPositionAllocator(
        "ns3::RandomRectanglePositionAllocator",
        "X",
        StringValue(
            "ns3::UniformRandomVariable[Min=0.0|Max=600.0]"),
        "Y",
        StringValue(
            "ns3::UniformRandomVariable[Min=0.0|Max=600.0]")
    );

    ueMobility.SetMobilityModel(
        "ns3::ConstantPositionMobilityModel");

    ueMobility.Install(ueNodes);

// ---------------------------
// LTE Helper
// ---------------------------

Ptr<LteHelper> lteHelper =
    CreateObject<LteHelper>();

// ---------------------------
// LTE Bandwidth
// ---------------------------

// Paper reports 15 MHz bandwidth.
// In ns-3 LTE, 15 MHz corresponds to 75 RBs.
uint8_t lteBandwidthRb = 75;

lteHelper->SetEnbDeviceAttribute(
    "DlBandwidth",
    UintegerValue(lteBandwidthRb)
);

lteHelper->SetEnbDeviceAttribute(
    "UlBandwidth",
    UintegerValue(lteBandwidthRb)
);

// ---------------------------
// Install LTE on Macro BS
// Paper: MBS Tx Power = 44 dBm
// ---------------------------

Config::SetDefault(
    "ns3::LteEnbPhy::TxPower",
    DoubleValue(44.0)
);

NetDeviceContainer macroEnbDevs =
    lteHelper->InstallEnbDevice(macroNodes);


// ---------------------------
// Install LTE on Small BSs
// Paper: SBS Tx Power = 18 dBm
// ---------------------------

Config::SetDefault(
    "ns3::LteEnbPhy::TxPower",
    DoubleValue(18.0)
);

NetDeviceContainer sbsEnbDevs =
    lteHelper->InstallEnbDevice(sbsNodes);


// ---------------------------
// Install LTE on UEs
// ---------------------------

NetDeviceContainer ueDevs =
    lteHelper->InstallUeDevice(ueNodes);

// ---------------------------
// Verify LTE installation
// ---------------------------

Ptr<LteEnbNetDevice> macroDev =
    macroEnbDevs.Get(0)->GetObject<LteEnbNetDevice>();

double macroTxPower =
    macroDev->GetPhy()->GetTxPower();

Ptr<LteEnbNetDevice> firstSbsDev =
    sbsEnbDevs.Get(0)->GetObject<LteEnbNetDevice>();

double sbsTxPower =
    firstSbsDev->GetPhy()->GetTxPower();

std::cout << "\n===== LTE Configuration =====\n";

std::cout << "Macro LTE devices = "
          << macroEnbDevs.GetN() << "\n";

std::cout << "SBS LTE devices   = "
          << sbsEnbDevs.GetN() << "\n";

std::cout << "UE LTE devices    = "
          << ueDevs.GetN() << "\n";

std::cout << "MBS Tx Power      = "
          << macroTxPower << " dBm\n";

std::cout << "SBS Tx Power      = "
          << sbsTxPower << " dBm\n";
std::cout << "LTE Bandwidth      = "
          << static_cast<uint32_t>(
                 macroDev->GetDlBandwidth())
          << " RBs (15 MHz)\n";
  // ---------------------------
    // Print topology information
    // ---------------------------

    std::cout << "\n===== HetNet Topology =====\n";

    Vector macroPos =
        macroNodes.Get(0)
            ->GetObject<MobilityModel>()
            ->GetPosition();

    std::cout << "MBS: ("
              << macroPos.x << ", "
              << macroPos.y << ", "
              << macroPos.z << ")\n";


    std::cout << "\nNumber of SBSs = "
              << sbsNodes.GetN() << "\n";

    std::cout << "Number of UEs = "
              << ueNodes.GetN() << "\n";

    std::cout << "Area = "
              << areaSize << " x "
              << areaSize << " m\n";

// ---------------------------
// Test Path Loss for UE 0
// ---------------------------

Ptr<Node> ue0 = ueNodes.Get(0);
Ptr<Node> mbs = macroNodes.Get(0);
Ptr<Node> sbs0 = sbsNodes.Get(0);

double distanceMacroKm =
    CalculateDistanceKm(ue0, mbs);

double distanceSbsKm =
    CalculateDistanceKm(ue0, sbs0);

double macroPathLoss =
    CalculateMacroPathLoss(distanceMacroKm);

double sbsPathLoss =
    CalculateSmallCellPathLoss(distanceSbsKm);

std::cout << "\n===== Path Loss Test: UE 0 =====\n";

std::cout << "Distance UE0 -> MBS  = "
          << distanceMacroKm
          << " km\n";

std::cout << "Macro Path Loss      = "
          << macroPathLoss
          << " dB\n";

std::cout << "Distance UE0 -> SBS0 = "
          << distanceSbsKm
          << " km\n";

std::cout << "SBS Path Loss        = "
          << sbsPathLoss
          << " dB\n";

// ---------------------------
// Find best BS for UE 0
// ---------------------------

double bestRxPower =
    44.0 - macroPathLoss;
double bestAssociationMetric = bestRxPower;

std::string bestBs = "MBS";

for (uint32_t j = 0; j < sbsNodes.GetN(); ++j)
{
    Ptr<Node> sbs = sbsNodes.Get(j);

    double distanceKm =
        CalculateDistanceKm(ue0, sbs);

    double pathLoss =
        CalculateSmallCellPathLoss(distanceKm);

    double rxPower =
        18.0 - pathLoss;

double associationMetric =
    rxPower + sbsAssociationBiasDb;

if (associationMetric > bestAssociationMetric)
{
    bestAssociationMetric = associationMetric;
    bestRxPower = rxPower;
    bestBs = "SBS " + std::to_string(j);
}

}

std::cout << "\n===== UE 0 Association Test =====\n";

std::cout << "Best BS = "
          << bestBs << "\n";

std::cout << "Best Received Power = "
          << bestRxPower << " dBm\n";

// ---------------------------
// Association test for all UEs
// ---------------------------

std::cout << "\n===== Association for All UEs =====\n";

// Save association information for every UE
std::vector<bool> ueIsMacro(numUes, true);

std::vector<uint32_t> ueServingSbs(numUes, 0);

std::vector<double> ueRxPowerDbm(numUes, 0.0);


for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
{
    Ptr<Node> ue = ueNodes.Get(i);

    // Start by assuming MBS is the best BS
    double macroDistanceKm =
        CalculateDistanceKm(ue, macroNodes.Get(0));

    double macroPL =
        CalculateMacroPathLoss(macroDistanceKm);

    double currentBestRxPower =
        44.0 - macroPL;

    double currentBestAssociationMetric =
        currentBestRxPower;

     std::string currentBestBs = "MBS";
     bool bestIsMacro = true;
     uint32_t bestSbsIndex = 0;

    // Compare with all SBSs
    for (uint32_t j = 0; j < sbsNodes.GetN(); ++j)
    {
        double sbsDistanceKm =
            CalculateDistanceKm(ue, sbsNodes.Get(j));

        double sbsPL =
            CalculateSmallCellPathLoss(sbsDistanceKm);

double sbsRxPower =
    18.0 - sbsPL;

// Bias is used only for association,
// not for physical received power.
double sbsAssociationMetric =
    sbsRxPower + sbsAssociationBiasDb;

if (sbsAssociationMetric >
    currentBestAssociationMetric)
{
    currentBestAssociationMetric =
        sbsAssociationMetric;

    currentBestRxPower =
        sbsRxPower;

            currentBestBs =
                "SBS " + std::to_string(j);
            bestIsMacro = false;
            bestSbsIndex = j;
        }
}
if (enableLteAttach)
{
    if (bestIsMacro)
    {
        lteHelper->Attach(
            ueDevs.Get(i),
            macroEnbDevs.Get(0)
        );
    }
    else
    {
        lteHelper->Attach(
            ueDevs.Get(i),
            sbsEnbDevs.Get(bestSbsIndex)
        );
        }
}

// Save association result
ueIsMacro[i] = bestIsMacro;
ueServingSbs[i] = bestSbsIndex;
ueRxPowerDbm[i] = currentBestRxPower;

    std::cout << "UE " << i
              << " -> " << currentBestBs
              << " | Rx Power = "
              << currentBestRxPower
              << " dBm\n";
}

// ---------------------------
// Count UEs associated with each SBS
// ---------------------------

std::vector<uint32_t> sbsAssociatedUeCount(numSbs, 0);

for (uint32_t i = 0; i < numUes; ++i)
{
    if (!ueIsMacro[i])
    {
        uint32_t sbsIndex = ueServingSbs[i];
        sbsAssociatedUeCount[sbsIndex]++;
    }
}

uint32_t sbsWithNoAssociatedUes = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{
    if (sbsAssociatedUeCount[j] == 0)
    {
        sbsWithNoAssociatedUes++;
    }
}

std::cout
    << "SBSs with no associated UEs = "
    << sbsWithNoAssociatedUes
    << " / " << numSbs
    << "\n";

// ---------------------------
// Initial SBS Sleep Control
// ---------------------------

// Put SBSs with zero associated UEs into Sleep.
uint32_t sleepingSbsCount = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{

if (dynamicSleep && sbsAssociatedUeCount[j] == 0)
{
    sbsIsOn[j] = false;
    sleepingSbsCount++;
}

}

std::cout
    << "Sleeping SBSs = "
    << sleepingSbsCount
    << " / " << numSbs
    << "\n";

// ---------------------------
// Signal, Interference,
// Noise and SINR for UE 0
// ---------------------------

// Use the actual serving BS of UE 0
double ue0SignalDbm =
    ueRxPowerDbm[0];

double ue0SignalWatt =
    DbmToWatt(ue0SignalDbm);

// ---------------------------
// Calculate interference
// ---------------------------

// Calculate interference from the MBS
// if UE 0 is connected to an SBS.

double ue0InterferenceWatt = 0.0;

if (!ueIsMacro[0])
{
    double macroRxDbm =
        44.0 - macroPathLoss;

    ue0InterferenceWatt +=
        DbmToWatt(macroRxDbm);
}

for (uint32_t j = 0; j < sbsNodes.GetN(); ++j)
{
    // Skip sleeping SBSs
    if (!sbsIsOn[j])
    {
        continue;
    }

    // Skip UE 0's serving SBS
    if (!ueIsMacro[0] && j == ueServingSbs[0])
    {
        continue;
    }

    double distanceKm =
        CalculateDistanceKm(
            ue0,
            sbsNodes.Get(j)
        );

    double pathLoss =
        CalculateSmallCellPathLoss(distanceKm);

    double interferenceDbm =
        18.0 - pathLoss;

    double interferenceWatt =
        DbmToWatt(interferenceDbm);

    ue0InterferenceWatt +=
        interferenceWatt;
}

// Convert total interference
// from Watt to dBm

double ue0InterferenceDbm =
    WattToDbm(ue0InterferenceWatt);


// ---------------------------
// Calculate noise
// ---------------------------

// IMPORTANT:
// The paper uses N0 * B in the SINR equation,
// but does not give a numerical N0 value.
//
// Implementation assumption:
// Thermal noise density = -174 dBm/Hz

double noiseDensityDbmHz = -174.0;

// Paper bandwidth = 15 MHz

double bandwidthHz = 15e6;

// Effective bandwidth per RB in our 60-RB analytical model
double rbBandwidthHz =
    bandwidthHz / paperTotalRbs;

// N = N0 + 10 log10(B)
double noisePowerDbm =
    noiseDensityDbmHz
    + 10.0 * std::log10(bandwidthHz);

// Convert noise from dBm to Watt
double noisePowerWatt =
    DbmToWatt(noisePowerDbm);


// ---------------------------
// Calculate SINR
// ---------------------------

// SINR = Signal / (Interference + Noise)

double ue0SinrLinear =
    ue0SignalWatt /
    (ue0InterferenceWatt + noisePowerWatt);

// Convert SINR to dB
double ue0SinrDb =
    10.0 * std::log10(ue0SinrLinear);

// ---------------------------
// Calculate Data Rate for UE 0
// ---------------------------

double ue0DataRateBps =
    rbBandwidthHz *
    std::log2(1.0 + ue0SinrLinear);

double ue0DataRateMbps =
    ue0DataRateBps / 1e6;

// ---------------------------
// Print results
// ---------------------------

std::cout
    << "\n===== SINR Test: UE 0 =====\n";

std::cout
    << "Signal Power       = "
    << ue0SignalDbm
    << " dBm\n";

std::cout
    << "Signal Power       = "
    << ue0SignalWatt
    << " W\n";

std::cout
    << "Interference Power = "
    << ue0InterferenceDbm
    << " dBm\n";

std::cout
    << "Interference Power = "
    << ue0InterferenceWatt
    << " W\n";

std::cout
    << "Noise Power        = "
    << noisePowerDbm
    << " dBm\n";

std::cout
    << "Noise Power        = "
    << noisePowerWatt
    << " W\n";

std::cout
    << "SINR Linear        = "
    << ue0SinrLinear
    << "\n";

std::cout
    << "SINR dB            = "
    << ue0SinrDb
    << " dB\n";

std::cout
    << "Data Rate          = "
    << ue0DataRateMbps
    << " Mbps\n";

// ---------------------------
// SINR and Data Rate for All UEs
// ---------------------------

std::vector<double> ueSinrLinear(numUes, 0.0);
std::vector<double> ueSinrDb(numUes, 0.0);
std::vector<double> ueDataRateMbps(numUes, 0.0);

std::cout
    << "\n===== SINR and Data Rate for All UEs =====\n";

for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
{
    Ptr<Node> ue = ueNodes.Get(i);

    // ---------------------------
    // Desired signal
    // ---------------------------

    double signalWatt =
        DbmToWatt(ueRxPowerDbm[i]);

    // ---------------------------
    // Interference
    // ---------------------------

    double interferenceWatt = 0.0;

    // If UE is connected to an SBS,
    // then the MBS is an interferer.
    if (!ueIsMacro[i])
    {
        double macroDistanceKm =
            CalculateDistanceKm(
                ue,
                macroNodes.Get(0)
            );

        double macroPL =
            CalculateMacroPathLoss(
                macroDistanceKm
            );

        double macroRxDbm =
            44.0 - macroPL;

        interferenceWatt +=
            DbmToWatt(macroRxDbm);
    }

    // Check interference from all SBSs
    for (uint32_t j = 0; j < sbsNodes.GetN(); ++j)
    {
// Skip sleeping SBSs
    if (!sbsIsOn[j])
    {
        continue;
    }
        // If this SBS is the serving SBS,
        // do NOT count it as interference.
        if (!ueIsMacro[i] &&
            j == ueServingSbs[i])
        {
            continue;
        }

        double distanceKm =
            CalculateDistanceKm(
                ue,
                sbsNodes.Get(j)
            );

        double pathLoss =
            CalculateSmallCellPathLoss(
                distanceKm
            );

        double sbsRxDbm =
            18.0 - pathLoss;

        interferenceWatt +=
            DbmToWatt(sbsRxDbm);
    }

    // ---------------------------
    // SINR
    // ---------------------------

    ueSinrLinear[i] =
        signalWatt /
        (interferenceWatt + noisePowerWatt);

    ueSinrDb[i] =
        10.0 *
        std::log10(ueSinrLinear[i]);

    // ---------------------------
    // Data Rate
    // ---------------------------

// Achievable data rate per resource block
double dataRateBps =
    rbBandwidthHz *
    std::log2(
        1.0 + ueSinrLinear[i]
    );

    ueDataRateMbps[i] =
        dataRateBps / 1e6;

    // ---------------------------
    // Print result
    // ---------------------------

    std::cout
        << "UE " << i
        << " | Serving BS = ";

    if (ueIsMacro[i])
    {
        std::cout << "MBS";
    }
    else
    {
        std::cout
            << "SBS "
            << ueServingSbs[i];
    }

    std::cout
        << " | SINR = "
        << ueSinrDb[i]
        << " dB"
        << " | Rate = "
        << ueDataRateMbps[i]
        << " Mbps\n";
}

// ---------------------------
// Count Users per Base Station
// ---------------------------

uint32_t macroUserCount = 0;

std::vector<uint32_t> sbsUserCount(
    numSbs,
    0
);

for (uint32_t i = 0; i < ueNodes.GetN(); ++i)
{
    if (ueIsMacro[i])
    {
        macroUserCount++;
    }
    else
    {
        sbsUserCount[ueServingSbs[i]]++;
    }
}


// ---------------------------
// Traffic Demand Model
// ---------------------------

// Dynamic per-UE traffic demand.
// Demand is zero while the UE is idle.
// When a session starts, its requested rate
// is sampled between minTrafficDemandMbps
// and maxTrafficDemandMbps.

std::vector<double> ueTrafficDemandMbps(
    numUes,
    0.0
);

// ---------------------------
// UE Session State
// ---------------------------

// false = UE currently has no active session
// true  = UE currently has an active session
std::vector<bool> ueSessionActive(
    numUes,
    false
);

// Time when the next session will start
std::vector<double> ueNextArrivalTime(
    numUes,
    0.0
);

// Time when the current session will end
std::vector<double> ueSessionEndTime(
    numUes,
    -1.0
);

Ptr<UniformRandomVariable> trafficRv =
    CreateObject<UniformRandomVariable>();

trafficRv->SetAttribute(
    "Min",
    DoubleValue(minTrafficDemandMbps)
);

trafficRv->SetAttribute(
    "Max",
    DoubleValue(maxTrafficDemandMbps)
);

// ---------------------------
// Poisson Session Arrivals
// ---------------------------

// A Poisson arrival process has
// exponentially distributed inter-arrival times.
//
// Implementation assumption:
// Each UE has its own session arrival process.

Ptr<ExponentialRandomVariable> arrivalRv =
    CreateObject<ExponentialRandomVariable>();

arrivalRv->SetAttribute(
    "Mean",
    DoubleValue(meanInterArrivalSeconds)
);

// Initially all UEs are idle.
// Generate the time of the first
// session arrival for every UE.

for (uint32_t i = 0; i < numUes; ++i)
{
    ueSessionActive[i] = false;

    ueTrafficDemandMbps[i] = 0.0;

    ueSessionEndTime[i] = -1.0;

    ueNextArrivalTime[i] =
        arrivalRv->GetValue();
}

// ---------------------------
// Required RBs for each UE
// ---------------------------

std::vector<uint32_t> ueRequiredRbs(numUes, 0);

// ---------------------------
// Calculate BS Load / Utilization
// ---------------------------

uint32_t macroUsedRbs = 0;

std::vector<uint32_t> sbsUsedRbs(
    numSbs,
    0
);



// ---------------------------
// Dynamic RB Allocation State
// ---------------------------

// IMPORTANT:
// The paper does not specify the exact
// RB scheduling algorithm.
//
// Implementation assumption:
// If demand exceeds capacity,
// allocate RBs proportionally.

std::vector<uint32_t> ueAllocatedRbs(
    numUes,
    0
);

// ---------------------------
// Actual UE Rate and QoS
// ---------------------------

std::vector<double> ueActualRateMbps(
    numUes,
    0.0
);

std::vector<bool> ueQosSatisfied(
    numUes,
    false
);

// ---------------------------
// Dynamic Traffic Update
// ---------------------------

std::ofstream resultsFile(
    !dynamicSleep ? "hetnet_always_on.csv" :
    useDqn ? (evalDqn ? "hetnet_dqn_eval.csv" : "hetnet_dqn.csv") : "hetnet_dynamic.csv"
);

if (!resultsFile.is_open())
{
    std::cerr << "Error opening results CSV\n";
    return 1;
}

resultsFile
    << "method,time_s,active_ues,mbs_active_ues,sbs_active_ues,"
    << "demand_mbps,actual_mbps,qos_ok,qos_ratio,"
    << "mbs_qos_ok,mbs_qos_ratio,sbs_qos_ok,sbs_qos_ratio,"
    << "mbs_requested_rbs,mbs_allocated_rbs,"
    << "sbs_requested_rbs_total,sbs_allocated_rbs_total,"
    << "max_sbs_requested_rbs,max_sbs_allocated_rbs,"
    << "active_sbs_with_traffic,overloaded_sbs,"
    << "total_power_w,on_sbs,sleep_sbs,saving_pct,reward\n";

SbsDqn agent;

if (evalDqn)
{
    if (!useDqn || !dynamicSleep)
    {
        std::cerr << "ERROR: Evaluation requires --useDqn=1 "
                  << "and --dynamicSleep=1\n";
        return 1;
    }

    if (!agent.Load(dqnModelPath))
    {
        std::cerr << "ERROR: Cannot load DQN model: "
                  << dqnModelPath << "\n";
        return 1;
    }

    std::cout << "DQN model loaded: " << dqnModelPath
              << " | Evaluation mode | Epsilon = 0\n";
}
std::vector<SbsDqn::State> previousStates(numSbs);
std::vector<int> previousActions(numSbs, 0);
std::vector<double> previousSbsUtilization(numSbs, 0.0);
double previousMacroUtilization = 0.0;
double previousReward = 0.0;
bool havePreviousTransition = false;

std::function<void()> updateTraffic;

updateTraffic = [&]()
{
    double currentTime =
        Simulator::Now().GetSeconds();

    uint32_t activeUes = 0;
    double totalTrafficMbps = 0.0;

    for (uint32_t i = 0; i < numUes; ++i)
    {
        // ---------------------------
        // End session
        // ---------------------------

        if (ueSessionActive[i] &&
            currentTime >= ueSessionEndTime[i])
        {
            ueSessionActive[i] = false;

            ueTrafficDemandMbps[i] = 0.0;

            ueSessionEndTime[i] = -1.0;

            // Schedule next session arrival
            ueNextArrivalTime[i] =
                currentTime +
                arrivalRv->GetValue();
        }

        // ---------------------------
        // Start session
        // ---------------------------

        if (!ueSessionActive[i] &&
            currentTime >= ueNextArrivalTime[i])
        {
            ueSessionActive[i] = true;

            // Requested rate:
            // Uniform between 1 and 10 Mbps
            ueTrafficDemandMbps[i] =
                trafficRv->GetValue();

            // Session remains active
            // for the configured duration
            ueSessionEndTime[i] =
                currentTime +
                sessionDurationSeconds;
        }

        // ---------------------------
        // Count current active traffic
        // ---------------------------

        if (ueSessionActive[i])
        {
            activeUes++;

            totalTrafficMbps +=
                ueTrafficDemandMbps[i];
        }
    }

// ---------------------------
// SBS Sleep / Wake + UE Offloading
// Preparation for DQN control
// ---------------------------

// Step 1: Find the preferred SBS for each active UE,
// independently of previous ON/OFF decisions.

std::vector<uint32_t> activeUesPerSbs(numSbs, 0);

for (uint32_t i = 0; i < numUes; ++i)
{
    if (!ueSessionActive[i])
    {
        continue;
    }

    Ptr<Node> ue = ueNodes.Get(i);

    double macroDistanceKm =
        CalculateDistanceKm(ue, macroNodes.Get(0));

    double bestScore =
        44.0 - CalculateMacroPathLoss(macroDistanceKm);

    int bestSbs = -1;

    for (uint32_t j = 0; j < numSbs; ++j)
    {
        double distanceKm =
            CalculateDistanceKm(ue, sbsNodes.Get(j));

        double sbsRxDbm =
            18.0 - CalculateSmallCellPathLoss(distanceKm);

        double score =
            sbsRxDbm + sbsAssociationBiasDb;

        if (score > bestScore)
        {
            bestScore = score;
            bestSbs = static_cast<int>(j);
        }
    }

    if (bestSbs >= 0)
    {
        activeUesPerSbs[bestSbs]++;
    }
}

// Step 2: DQN or heuristic SBS control.
// 82 global features + local demand + SBS identity.

std::vector<SbsDqn::State> stepStates(numSbs);
std::vector<int> stepActions(numSbs, 1);

for (uint32_t j = 0; j < numSbs; ++j)
{
    SbsDqn::State state{};

    for (uint32_t k = 0; k < numSbs; ++k)
    {
        state[k] = previousSbsUtilization[k];
        state[42 + k] = sbsIsOn[k] ? 1.0 : 0.0;
    }

    state[40] = previousMacroUtilization;
    state[41] = static_cast<double>(activeUes) / numUes;

    state[82] = std::min(
        1.0, static_cast<double>(activeUesPerSbs[j]) / 10.0);

    state[83] = static_cast<double>(j + 1) / numSbs;

    stepStates[j] = state;
}

if (dynamicSleep && useDqn && !evalDqn && havePreviousTransition)
{
    for (uint32_t j = 0; j < numSbs; ++j)
    {
        agent.Remember(
            previousStates[j],
            previousActions[j],
            previousReward,
            stepStates[j],
            false);
    }

    agent.Train();
}

for (uint32_t j = 0; j < numSbs; ++j)
{
    if (!dynamicSleep)
    {
        stepActions[j] = 1;
    }
    else if (useDqn)
    {
        // Safety constraint: no preferred active UE -> sleep.
        stepActions[j] = activeUesPerSbs[j] == 0
            ? 0 : (evalDqn ? agent.GreedyAct(stepStates[j]) : agent.Act(stepStates[j]));
    }
    else
    {
        // Original heuristic retained for comparison.
        stepActions[j] =
            activeUesPerSbs[j] >= 2 ? 1 : 0;
    }

    sbsIsOn[j] = stepActions[j] == 1;
}

// Step 3: Reassociate active UEs to the best
// available ON SBS, or to the MBS if necessary.

for (uint32_t i = 0; i < numUes; ++i)
{
    if (!ueSessionActive[i])
    {
        continue;
    }

    Ptr<Node> ue = ueNodes.Get(i);

    double macroDistanceKm =
        CalculateDistanceKm(ue, macroNodes.Get(0));

    double macroRxDbm =
        44.0 - CalculateMacroPathLoss(macroDistanceKm);

    double bestScore = macroRxDbm;
    double bestRxDbm = macroRxDbm;
    int bestSbs = -1;

    for (uint32_t j = 0; j < numSbs; ++j)
    {
        if (!sbsIsOn[j])
        {
            continue;
        }

        double distanceKm =
            CalculateDistanceKm(ue, sbsNodes.Get(j));

        double sbsRxDbm =
            18.0 - CalculateSmallCellPathLoss(distanceKm);

        double score =
            sbsRxDbm + sbsAssociationBiasDb;

        if (score > bestScore)
        {
            bestScore = score;
            bestRxDbm = sbsRxDbm;
            bestSbs = static_cast<int>(j);
        }
    }

    ueIsMacro[i] = (bestSbs < 0);

    if (bestSbs >= 0)
    {
        ueServingSbs[i] =
            static_cast<uint32_t>(bestSbs);
    }

    ueRxPowerDbm[i] = bestRxDbm;
}


// ---------------------------
// Recalculate SINR and Rate
// after SBS Sleep / Wake
// ---------------------------

for (uint32_t i = 0; i < numUes; ++i)
{
    if (!ueSessionActive[i])
    {
        continue;
    }

    Ptr<Node> ue = ueNodes.Get(i);

    double signalWatt =
        DbmToWatt(ueRxPowerDbm[i]);

    double interferenceWatt = 0.0;

    // MBS interference for SBS-served UEs
    if (!ueIsMacro[i])
    {
        double distanceKm =
            CalculateDistanceKm(ue, macroNodes.Get(0));

        double macroRxDbm =
            44.0 - CalculateMacroPathLoss(distanceKm);

        interferenceWatt += DbmToWatt(macroRxDbm);
    }

    // Interference from ON SBSs only
    for (uint32_t j = 0; j < numSbs; ++j)
    {
        if (!sbsIsOn[j])
        {
            continue;
        }

        if (!ueIsMacro[i] && j == ueServingSbs[i])
        {
            continue;
        }

        double distanceKm =
            CalculateDistanceKm(ue, sbsNodes.Get(j));

        double sbsRxDbm =
            18.0 - CalculateSmallCellPathLoss(distanceKm);

        interferenceWatt += DbmToWatt(sbsRxDbm);
    }

    ueSinrLinear[i] =
        signalWatt / (interferenceWatt + noisePowerWatt);

    ueSinrDb[i] =
        10.0 * std::log10(ueSinrLinear[i]);

// Rate per RB in Mbps
ueDataRateMbps[i] =
    rbBandwidthHz *
    std::log2(1.0 + ueSinrLinear[i]) / 1e6;

}

// ---------------------------
// Dynamic Required RBs
// ---------------------------

// Reset previous time-step values

for (uint32_t i = 0; i < numUes; ++i)
{
    ueRequiredRbs[i] = 0;
}

macroUsedRbs = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{
    sbsUsedRbs[j] = 0;
}


// Calculate required RBs
// only for currently active UEs

for (uint32_t i = 0; i < numUes; ++i)
{
    if (ueSessionActive[i] &&
        ueDataRateMbps[i] > 0.0)
    {

// Number of RBs required to meet UE demand
double requiredRbs =
    ueTrafficDemandMbps[i] /
    ueDataRateMbps[i];

ueRequiredRbs[i] =
    static_cast<uint32_t>(
        std::ceil(requiredRbs)
    );


        // Add demand to serving BS

        if (ueIsMacro[i])
        {
            macroUsedRbs +=
                ueRequiredRbs[i];
        }
        else
        {
            sbsUsedRbs[
                ueServingSbs[i]
            ] += ueRequiredRbs[i];
        }
    }
}


// ---------------------------
// Dynamic BS Load
// ---------------------------

double currentMacroLoad =
    static_cast<double>(macroUsedRbs) /
    paperTotalRbs;

uint32_t activeSbsCount = 0;
uint32_t overloadedSbsCount = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{
    if (sbsUsedRbs[j] > 0)
    {
        activeSbsCount++;
    }

    if (sbsUsedRbs[j] > paperTotalRbs)
    {
        overloadedSbsCount++;
    }
}

// ---------------------------
// Dynamic MBS RB Allocation
// ---------------------------

// Reset UE allocations for this time step
for (uint32_t i = 0; i < numUes; ++i)
{
    ueAllocatedRbs[i] = 0;
}

uint32_t macroAllocatedTotal = 0;


// Case 1:
// MBS has enough RBs for all requests

if (macroUsedRbs <= paperTotalRbs)
{
    for (uint32_t i = 0; i < numUes; ++i)
    {
        if (ueSessionActive[i] &&
            ueIsMacro[i])
        {
            ueAllocatedRbs[i] =
                ueRequiredRbs[i];

            macroAllocatedTotal +=
                ueAllocatedRbs[i];
        }
    }
}


// Case 2:
// MBS is overloaded.
// Distribute the 60 RBs proportionally.

else
{
    for (uint32_t i = 0; i < numUes; ++i)
    {
        if (ueSessionActive[i] &&
            ueIsMacro[i] &&
            ueRequiredRbs[i] > 0)
        {
            double share =
                static_cast<double>(
                    ueRequiredRbs[i]
                )
                /
                static_cast<double>(
                    macroUsedRbs
                );

            uint32_t allocated =
                static_cast<uint32_t>(
                    std::floor(
                        share *
                        paperTotalRbs
                    )
                );

            // Never allocate more than requested
            if (allocated > ueRequiredRbs[i])
            {
                allocated =
                    ueRequiredRbs[i];
            }

            ueAllocatedRbs[i] =
                allocated;

            macroAllocatedTotal +=
                allocated;
        }
    }


    // ---------------------------
    // Distribute leftover RBs
    // ---------------------------

    while (macroAllocatedTotal <
           paperTotalRbs)
    {
        bool rbAssigned = false;

        for (uint32_t i = 0;
             i < numUes &&
             macroAllocatedTotal <
                 paperTotalRbs;
             ++i)
        {
            if (ueSessionActive[i] &&
                ueIsMacro[i] &&
                ueAllocatedRbs[i] <
                    ueRequiredRbs[i])
            {
                ueAllocatedRbs[i]++;

                macroAllocatedTotal++;

                rbAssigned = true;
            }
        }

        // Safety check
        if (!rbAssigned)
        {
            break;
        }
    }
}

// ---------------------------
// Dynamic SBS RB Allocation
// ---------------------------

std::vector<uint32_t> sbsAllocatedTotal(
    numSbs,
    0
);

for (uint32_t j = 0; j < numSbs; ++j)
{
    // ---------------------------
    // Case 1:
    // SBS has enough capacity
    // ---------------------------

    if (sbsUsedRbs[j] <= paperTotalRbs)
    {
        for (uint32_t i = 0; i < numUes; ++i)
        {
            if (ueSessionActive[i] &&
                !ueIsMacro[i] &&
                ueServingSbs[i] == j)
            {
                ueAllocatedRbs[i] =
                    ueRequiredRbs[i];

                sbsAllocatedTotal[j] +=
                    ueAllocatedRbs[i];
            }
        }
    }

    // ---------------------------
    // Case 2:
    // SBS is overloaded
    // ---------------------------

    else
    {
        for (uint32_t i = 0; i < numUes; ++i)
        {
            if (ueSessionActive[i] &&
                !ueIsMacro[i] &&
                ueServingSbs[i] == j &&
                ueRequiredRbs[i] > 0)
            {
                double share =
                    static_cast<double>(
                        ueRequiredRbs[i]
                    )
                    /
                    static_cast<double>(
                        sbsUsedRbs[j]
                    );

                uint32_t allocated =
                    static_cast<uint32_t>(
                        std::floor(
                            share *
                            paperTotalRbs
                        )
                    );

                if (allocated >
                    ueRequiredRbs[i])
                {
                    allocated =
                        ueRequiredRbs[i];
                }

                ueAllocatedRbs[i] =
                    allocated;

                sbsAllocatedTotal[j] +=
                    allocated;
            }
        }

        // ---------------------------
        // Distribute leftover RBs
        // ---------------------------

        while (sbsAllocatedTotal[j] <
               paperTotalRbs)
        {
            bool rbAssigned = false;

            for (uint32_t i = 0;
                 i < numUes &&
                 sbsAllocatedTotal[j] <
                     paperTotalRbs;
                 ++i)
            {
                if (ueSessionActive[i] &&
                    !ueIsMacro[i] &&
                    ueServingSbs[i] == j &&
                    ueAllocatedRbs[i] <
                        ueRequiredRbs[i])
                {
                    ueAllocatedRbs[i]++;

                    sbsAllocatedTotal[j]++;

                    rbAssigned = true;
                }
            }

            if (!rbAssigned)
            {
                break;
            }
        }
    }
}


// ---------------------------
// SBS Allocation Check
// ---------------------------

uint32_t maxSbsAllocated = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{
    if (sbsAllocatedTotal[j] >
        maxSbsAllocated)
    {
        maxSbsAllocated =
            sbsAllocatedTotal[j];
    }
}

// ---------------------------
// Dynamic Actual Rate and QoS
// ---------------------------

uint32_t dynamicQosSatisfiedCount = 0;
double totalActualRateMbps = 0.0;

for (uint32_t i = 0; i < numUes; ++i)
{
    // Reset values for this time step
    ueActualRateMbps[i] = 0.0;
    ueQosSatisfied[i] = false;

    // QoS is evaluated only for active UEs
    if (ueSessionActive[i])
    {

// Actual rate = rate per RB * allocated RBs
ueActualRateMbps[i] =
    ueDataRateMbps[i] *
    static_cast<double>(ueAllocatedRbs[i]);

        totalActualRateMbps +=
            ueActualRateMbps[i];

        if (ueActualRateMbps[i] >=
            ueTrafficDemandMbps[i])
        {
            ueQosSatisfied[i] = true;

            dynamicQosSatisfiedCount++;
        }
    }
}

// ---------------------------
// QoS by serving BS type
// ---------------------------

uint32_t macroActive = 0;
uint32_t sbsActive = 0;
uint32_t macroQos = 0;
uint32_t sbsQos = 0;

for (uint32_t i = 0; i < numUes; ++i)
{
    if (!ueSessionActive[i])
        continue;

    if (ueIsMacro[i])
    {
        macroActive++;

        if (ueQosSatisfied[i])
            macroQos++;
    }
    else
    {
        sbsActive++;

        if (ueQosSatisfied[i])
            sbsQos++;
    }
}

std::cout
    << "MBS QoS = " << macroQos << "/" << macroActive
    << " | SBS QoS = " << sbsQos << "/" << sbsActive
    << "\n";

// Extra statistics for detailed CSV evaluation.
// -1 means N/A when no UE is attached to that BS type.
double macroQosRatioCsv =
    macroActive > 0
        ? static_cast<double>(macroQos) / macroActive
        : -1.0;

double sbsQosRatioCsv =
    sbsActive > 0
        ? static_cast<double>(sbsQos) / sbsActive
        : -1.0;

uint32_t csvTotalSbsRequestedRbs = 0;
uint32_t csvMaxSbsRequestedRbs = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{
    csvTotalSbsRequestedRbs += sbsUsedRbs[j];

    if (sbsUsedRbs[j] > csvMaxSbsRequestedRbs)
    {
        csvMaxSbsRequestedRbs = sbsUsedRbs[j];
    }
}


// ---------------------------
// Actual BS Utilization
// ---------------------------

double macroActualUtilization =
    static_cast<double>(macroAllocatedTotal) /
    paperTotalRbs;

uint32_t totalSbsAllocatedRbs = 0;
uint32_t fullyUtilizedSbsCount = 0;
std::vector<double> sbsUtilization(numSbs, 0.0);

for (uint32_t j = 0; j < numSbs; ++j)
{
    totalSbsAllocatedRbs += sbsAllocatedTotal[j];

    sbsUtilization[j] =
        static_cast<double>(sbsAllocatedTotal[j]) /
        paperTotalRbs;


    if (sbsAllocatedTotal[j] == paperTotalRbs)
    {
        fullyUtilizedSbsCount++;
    }
}

// DQN State: SBS utilization + MBS utilization
// + active UE ratio + SBS ON/OFF states

std::vector<double> dqnState = sbsUtilization;

dqnState.push_back(macroActualUtilization);

dqnState.push_back(
    static_cast<double>(activeUes) / numUes
);

for (uint32_t j = 0; j < numSbs; ++j)
{
    dqnState.push_back(sbsIsOn[j] ? 1.0 : 0.0);
}

std::cout << "DQN State Size = "
          << dqnState.size() << "\n";

double averageSbsUtilization =
    static_cast<double>(totalSbsAllocatedRbs) /
    (numSbs * paperTotalRbs);

std::cout
    << "Actual Utilization | MBS = "
    << macroActualUtilization * 100.0
    << " % | Average SBS = "
    << averageSbsUtilization * 100.0
    << " % | Fully Utilized SBSs = "
    << fullyUtilizedSbsCount
    << " / " << numSbs
    << "\n";

// ---------------------------
// Power Consumption Model
// ---------------------------

// Assumed EARTH-style power parameters.
// These numerical values are not specified in the paper.
// N_TRX = 1 for each base station.

const double macroP0W = 130.0;
const double macroDelta = 4.7;

const double sbsP0W = 30.0;
const double sbsDelta = 4.0;
const double sbsSleepPowerW = 4.3;

// Convert transmit power from dBm to Watts.
double macroTxPowerW = DbmToWatt(44.0);
double sbsTxPowerW = DbmToWatt(18.0);

// MBS is always ON.
double macroPowerW =
    macroP0W + macroDelta * macroTxPowerW;

// Calculate power of all SBSs.
double totalSbsPowerW = 0.0;
uint32_t onSbsCount = 0;

for (uint32_t j = 0; j < numSbs; ++j)
{
    if (sbsIsOn[j])
    {
        totalSbsPowerW +=
            sbsP0W + sbsDelta * sbsTxPowerW;

        onSbsCount++;
    }
    else
    {
        totalSbsPowerW += sbsSleepPowerW;
    }
}

double totalNetworkPowerW =
    macroPowerW + totalSbsPowerW;

// Always-ON reference power
double alwaysOnPowerW =
    macroPowerW +
    numSbs * (sbsP0W + sbsDelta * sbsTxPowerW);

// QoS fraction
double qosRatio =
    activeUes > 0
        ? static_cast<double>(dynamicQosSatisfiedCount) /
              activeUes
        : 1.0;


// Reward equation from the paper:
// R = -alpha * total power + beta * satisfied UEs

// Assumed weights because the paper does not specify them
const double alpha = 1.0 / alwaysOnPowerW;
const double beta = 0.03;

double reward =
    -alpha * totalNetworkPowerW
    + beta * dynamicQosSatisfiedCount;

double savingPct =
    100.0 *
    (1.0 - totalNetworkPowerW / alwaysOnPowerW);

// Store transitions and update DQN.
if (dynamicSleep && useDqn && !evalDqn)
{
    previousStates = stepStates;
    previousActions = stepActions;
    previousReward = reward;
    havePreviousTransition = true;

    if (currentTime + trafficTimeStepSeconds >
        simulationTimeSeconds)
    {
        for (uint32_t j = 0; j < numSbs; ++j)
        {
            agent.Remember(
                stepStates[j], stepActions[j],
                reward, stepStates[j], true);
        }

        agent.Train();
    }

    agent.DecayEpsilon();

    std::cout << "DQN epsilon = " << agent.epsilon
              << " | Replay = " << agent.replay.size()
              << "\n";
}

previousSbsUtilization = sbsUtilization;
previousMacroUtilization = macroActualUtilization;

// Save one row per time step
resultsFile
    << (!dynamicSleep ? "Always_ON" :
        (useDqn ? (evalDqn ? "DQN_Eval" : "DQN_Train")
                : "Heuristic"))
    << ","
    << currentTime << ","
    << activeUes << ","
    << macroActive << ","
    << sbsActive << ","
    << totalTrafficMbps << ","
    << totalActualRateMbps << ","
    << dynamicQosSatisfiedCount << ","
    << qosRatio << ","
    << macroQos << ","
    << macroQosRatioCsv << ","
    << sbsQos << ","
    << sbsQosRatioCsv << ","
    << macroUsedRbs << ","
    << macroAllocatedTotal << ","
    << csvTotalSbsRequestedRbs << ","
    << totalSbsAllocatedRbs << ","
    << csvMaxSbsRequestedRbs << ","
    << maxSbsAllocated << ","
    << activeSbsCount << ","
    << overloadedSbsCount << ","
    << totalNetworkPowerW << ","
    << onSbsCount << ","
    << (numSbs - onSbsCount) << ","
    << savingPct << ","
    << reward << "\n";
     resultsFile.flush();

std::cout
    << "Experiment = "
    << (dynamicSleep ? "Dynamic Sleep" : "Always ON")
    << " | Power Saving = "
    << savingPct
    << " % | Reward = "
    << reward
    << "\n";

std::cout
    << "Power | MBS = "
    << macroPowerW
    << " W | SBSs = "
    << totalSbsPowerW
    << " W | Total = "
    << totalNetworkPowerW
    << " W | SBSs ON = "
    << onSbsCount
    << " / " << numSbs
    << "\n";

    // ---------------------------
    // Print current traffic state
    // ---------------------------

std::cout
    << "Time = "
    << currentTime
    << " s"
    << " | Active UEs = "
    << activeUes
    << " / "
    << numUes
    << " | Demand = "
    << totalTrafficMbps
    << " Mbps"
    << " | MBS Requested RBs = "
    << macroUsedRbs
    << " / "
    << paperTotalRbs
    << " | MBS Requested Load = "
    << currentMacroLoad * 100.0
    << " %"
    << " | SBSs With Traffic = "
    << activeSbsCount
<< " | MBS Allocated = "
<< macroAllocatedTotal
<< " / "
<< paperTotalRbs
<< " | Max SBS Allocated = "
<< maxSbsAllocated
<< " / "
<< paperTotalRbs
<< " | Actual Rate = "
<< totalActualRateMbps
<< " Mbps"
<< " | QoS = "
<< dynamicQosSatisfiedCount
<< " / "
<< activeUes
<< " | Overloaded SBSs = "
<< overloadedSbsCount
<< "\n";

    // ---------------------------
    // Schedule next update
    // ---------------------------

    if (currentTime + trafficTimeStepSeconds
        <= simulationTimeSeconds)
    {
        Simulator::Schedule(
            Seconds(trafficTimeStepSeconds),
            updateTraffic
        );
    }
};


// ---------------------------
// Start Dynamic Traffic
// ---------------------------

std::cout
    << "\n===== Dynamic Traffic Over Time =====\n";

Simulator::ScheduleNow(updateTraffic);


// ---------------------------
// Run Simulation
// ---------------------------

Simulator::Stop(
    Seconds(
        simulationTimeSeconds +
        trafficTimeStepSeconds
    )
);

Simulator::Run();

if (dynamicSleep && useDqn && !evalDqn)
{
    if (!agent.Save(dqnModelPath))
    {
        std::cerr << "ERROR: Could not save DQN model: "
                  << dqnModelPath << "\n";
        return 1;
    }

    std::cout << "DQN model saved: " << dqnModelPath << "\n";
}
Simulator::Destroy();

    return 0;
}
