#pragma once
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
