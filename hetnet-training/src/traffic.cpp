#include "hetnet/environment.hpp"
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
