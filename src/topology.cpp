#include "hetnet/environment.hpp"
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
