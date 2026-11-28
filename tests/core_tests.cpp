#include "hetnet/environment.hpp"

namespace hetnet {
struct EnvironmentTest {
    static void Require(bool pass, const std::string& message) {
        if (!pass) throw std::runtime_error(message);
    }
    static void Near(double actual, double expected, const std::string& message) {
        Require(std::abs(actual - expected) <= 1e-8 * std::max(1.0, std::abs(expected)), message);
    }
    static Environment Fixture(uint32_t ues = 1, uint32_t sbs = 1) {
        HetnetConfig c;
        c.sbs = sbs; c.ues = ues; c.warmup = 0; c.duration = 4; c.minSwitchInterval = 0;
        Environment e(c);
        e.positionRv = CreateObject<UniformRandomVariable>();
        e.positionRv->SetStream(123);
        e.shadowRv = CreateObject<NormalRandomVariable>();
        e.MakeTopology();
        e.users.assign(ues, User{});
        e.on.assign(sbs + 1, 0); e.on[0] = 1;
        e.waking.assign(sbs + 1, false); e.wakeComplete.assign(sbs + 1, 0);
        e.lastSwitch.assign(sbs + 1, 0); e.sessionIds.assign(ues, 0);
        return e;
    }
    static void Radio() {
        auto e = Fixture();
        Near(Watt(30), 1, "dBm to W");
        e.users[0].demand = 5; e.users[0].serving = 0;
        e.gain[0][0] = 1e-10; e.gain[0][1] = 1e-9;
        const double hz = 15e6 / 60;
        const double noise = 1e-3 * std::pow(10, (-174 + 10 * std::log10(hz) + 9) / 10);
        const double signal = std::pow(10, (44.0 - 30) / 10) * 1e-10 / 60;
        const double expected = hz * std::log2(1 + signal / noise) / 1e6;
        Near(e.Rates({0, 0})[0], expected, "one-link Shannon rate and noise scope");
        e.on[1] = 1;
        Require(e.Rates({0, 1})[0] < e.Rates({0, 0})[0], "interference must reduce rate");
        Simulator::Destroy();
    }
    static void Resources() {
        auto e = Fixture(100);
        for (auto& u : e.users) { u.demand = 5; u.serving = 0; }
        e.Allocate(std::vector<double>(100, 0.6));
        uint32_t total = 0;
        for (auto& u : e.users) total += u.allocated;
        Require(total == 60, "overload must consume exactly the RB budget");
        e.users.assign(100, User{}); e.users[0].demand = 1;
        e.Evaluate();
        Require(e.users[0].delivered <= 1, "delivered demand cap");
        Simulator::Destroy();
    }
    static void Admission() {
        auto e = Fixture(8); e.c.association = "admission"; e.c.rbs = 2;
        for (auto& u : e.users) u.demand = 10;
        e.Evaluate();
        Require(e.snapshot.active == 8, "rejected users remain in denominator");
        uint32_t admitted = 0, rbs = 0;
        for (const auto& u : e.users) {
            rbs += u.allocated;
            if (u.serving >= 0) {
                ++admitted;
                Require(u.delivered + EPS >= std::min(1.0, u.demand), "protected QoS target");
            }
        }
        Require(admitted <= 2 && rbs <= 2, "admission cannot create resources");
        e.c.sensitivity = 1000; e.Evaluate();
        Require(e.snapshot.disconnected == 8 && e.snapshot.delivered == 0, "coverage outage");
        Simulator::Destroy();
    }
    static void Wake() {
        auto e = Fixture(); e.c.wakeDelay = 2; e.c.wakePower = 20;
        e.Evaluate(); e.ApplyAction(1);
        Require(e.waking[1] && !e.on[1] && !e.CanSwitch(1), "boot excludes service and re-toggle");
        Simulator::Schedule(Seconds(3), [&]() { e.Accumulate(); });
        Simulator::Stop(Seconds(3.1)); Simulator::Run();
        Require(!e.waking[1] && e.on[1], "boot completion");
        Near(e.interval.energyJ, 130 * 3 + 20 * 2 + 56, "piecewise boot energy integral");
        Simulator::Destroy();
    }
    static void Link(Environment& e, uint32_t u, uint32_t b, double pathLoss) {
        e.loss[u][b] = pathLoss;
        e.gain[u][b] = std::pow(10.0, -pathLoss / 10.0);
    }
    static void SbsFirst() {
        auto e = Fixture(1, 2); e.c.association = "sbs-first"; e.on = {1, 1, 1};
        e.ueNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(Vector(0, 0, 1.5));
        e.bsNodes.Get(1)->GetObject<MobilityModel>()->SetPosition(Vector(10, 0, 10));
        e.bsNodes.Get(2)->GetObject<MobilityModel>()->SetPosition(Vector(100, 0, 10));
        // Controlled channel gains: farther SBS 2 has higher SINR; macro is stronger still.
        Link(e, 0, 0, 40); Link(e, 0, 1, 80); Link(e, 0, 2, 70);
        e.users[0].demand = 2; e.Evaluate();
        Require(e.users[0].serving == 2 && e.users[0].delivered + EPS >= 2,
                "Highest-SINR SBS wins ahead of nearer SBS and stronger macro");
        e.users[0].serving = 2;
        const double smallCapacity = e.Rates({0, 0, 0})[0] * e.c.rbs;
        e.users[0].serving = 0;
        const double macroCapacity = e.Rates({0, 0, 0})[0] * e.c.rbs;
        e.users[0].demand = smallCapacity + 1;
        Require(macroCapacity > e.users[0].demand, "Macro fixture can supply full demand");
        e.Evaluate();
        Require(e.users[0].serving == 2 && e.users[0].serviceTarget == 1 && e.users[0].qos,
                "SBS minimum precedes macro full demand");
        e.users[0].demand = 2; e.on[2] = 0; e.waking[2] = true; e.Evaluate();
        Require(e.users[0].serving == 1, "Booting or sleeping SBS cannot be selected");
        e.on[1] = 0; e.Evaluate();
        Require(e.users[0].serving == 0, "Macro fallback with no suitable SBS");
        Link(e, 0, 0, 250); e.Evaluate();
        Require(e.snapshot.active == 1 && e.snapshot.disconnected == 1,
                "Infeasible user remains visible in denominator");
        Simulator::Destroy();

        auto f = Fixture(2, 2); f.c.association = "sbs-first"; f.c.rbs = 2; f.on = {1, 1, 1};
        Link(f, 0, 0, 40); Link(f, 0, 1, 200); Link(f, 0, 2, 50);
        Link(f, 1, 0, 40); Link(f, 1, 1, 70); Link(f, 1, 2, 60);
        f.users[0].demand = 1; f.users[0].serving = 2;
        f.users[0].demand = 1.5 * f.Rates({0, 0, 0})[0];
        f.users[1].demand = 1; f.Evaluate();
        Require(f.users[0].serving == 2 && f.users[1].serving == 1 &&
                f.users[1].serviceTarget == f.users[1].demand,
                "Try second SBS full demand before first SBS minimum or macro");
        Require(f.users[0].delivered + EPS >= f.users[0].serviceTarget,
                "New admission preserves earlier target");
        Link(f, 0, 1, 55); Link(f, 1, 1, 50); Link(f, 1, 2, 200);
        f.Evaluate();
        Require(f.users[0].serving == 2 && f.users[0].qos && f.users[1].serving == 1 && f.users[1].qos,
                "Reclaim surplus before macro while preserving every admitted QoS floor");
        Require(f.users[0].serviceTarget == 1 && f.users[0].allocated == 1,
                "Earlier full-demand target and RBs are reduced only to the QoS floor");
        Simulator::Destroy();
    }
    static void QosRecovery() {
        auto e = Fixture(2); e.c.association = "sbs-first"; e.c.rbs = 2; e.on = {1, 1};
        for (uint32_t u = 0; u < 2; ++u) { Link(e, u, 0, 40); Link(e, u, 1, 70); }
        e.users[0].demand = 1; e.users[0].serving = 1;
        const double rbRate = e.Rates({0, 0})[0];
        e.users[0].demand = 1.5 * rbRate; e.users[1].demand = 1;
        e.Evaluate();
        Require(e.users[0].serving == 1 && e.users[1].serving == 1 &&
                e.users[0].qos && e.users[1].qos, "SBS recovery precedes feasible macro full service");
        Require(e.users[0].serviceTarget == 1 && e.users[0].allocated == 1 &&
                e.users[1].allocated == 1, "Two-user overload shares RBs at minimum service");
        // A new weak user cannot justify degrading an existing user.
        Link(e, 1, 0, 250); Link(e, 1, 1, 250); e.Evaluate();
        Require(e.users[1].serving == -1 && e.users[0].serviceTarget == e.users[0].demand &&
                e.users[0].delivered + EPS >= e.users[0].demand,
                "Failed recovery rolls back full targets and allocation");
        // Surplus upgrades are attempted after everybody has a minimum reservation.
        Link(e, 1, 0, 40); Link(e, 1, 1, 70);
        e.c.rbs = 8; e.users[0].demand = 2; e.users[1].demand = 2; e.Evaluate();
        Require(e.users[0].delivered + EPS >= 2 && e.users[1].delivered + EPS >= 2,
                "Low load still supplies full demand to both users");
        e.c.rbs = 1; e.Evaluate();
        uint32_t admitted = 0;
        for (const auto& u : e.users) if (u.serving >= 0) {
            ++admitted; Require(u.qos, "Resource scarcity never silently accepts sub-QoS service");
        }
        Require(admitted <= 2, "Independent cell budgets remain bounded");
        Simulator::Destroy();
    }
    static void AdmissionLoadLowerBound() {
        auto e = Fixture(3, 2); e.on = {1, 1, 1};
        for (uint32_t trial = 0; trial < 12; ++trial) {
            for (uint32_t u = 0; u < 3; ++u)
                for (uint32_t b = 0; b <= 2; ++b)
                    Link(e, u, b, 70 + ((u * 13 + b * 17 + trial * 7) % 40));
            e.users.assign(3, User{});
            e.users[0].serving = 1; e.users[1].serving = 2;
            for (auto& user : e.users) { user.demand = 2; user.serviceTarget = 2; }
            const auto lower = e.SolveAllocation().first;
            e.users[2].serving = trial % 3;
            const auto cold = e.SolveAllocation();
            std::vector<uint32_t> allocation;
            for (const auto& user : e.users) allocation.push_back(user.allocated);
            const auto warm = e.SolveAllocation(lower);
            Require(cold.first == warm.first, "Same-snapshot lower bound preserves least fixed point");
            for (uint32_t u = 0; u < 3; ++u) {
                Near(cold.second[u], warm.second[u], "Cold/warm RB rates agree");
                Require(e.users[u].allocated == allocation[u], "Cold/warm RB allocation agrees");
            }
        }
        Simulator::Destroy();
    }
};
}

int main() {
    try {
        hetnet::EnvironmentTest::Radio();
        hetnet::EnvironmentTest::Resources();
        hetnet::EnvironmentTest::Admission();
        hetnet::EnvironmentTest::Wake();
        hetnet::EnvironmentTest::SbsFirst();
        hetnet::EnvironmentTest::AdmissionLoadLowerBound();
        hetnet::EnvironmentTest::QosRecovery();
        std::cout << "PASS: units, interference, resource limits, demand caps, admission, outage, boot timing/energy\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
