#include "hetnet/environment.hpp"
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
