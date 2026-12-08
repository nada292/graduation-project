#pragma once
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
