// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/core/uarch/exu.h"
#include <algorithm>
#include <stdexcept>
namespace vfsim {
namespace {
std::string formKey(const Uop &u) {
  return u.op + "." +
         (u.profile->resolvedForm.empty() ? u.form : u.profile->resolvedForm);
}
std::string resourceKey(const Uop &u) {
  return u.profile->executionResource.empty() ? "op:" + formKey(u)
                                              : u.profile->executionResource;
}
} // namespace
EXU::EXU(const UarchConfig &cfg, const ParamDB &db)
    : cfg_(cfg), db_(db), lastPort_(cfg.issuePorts), lastFu_(cfg.issuePorts),
      subExus_(cfg.issuePorts), entryCycle_(cfg.issuePorts, -1000000000),
      overrideReady_(cfg.issuePorts), completionCycles_(cfg.issuePorts),
      inflight_(cfg.issuePorts) {
  for (auto &port : subExus_)
    for (const auto &name : db.bundle().executionResources)
      port[name] = {};
  for (auto &fu : lastFu_) {
    fu["ALU"] = {};
    fu["SFU"] = {};
  }
  for (auto &banks : completionCycles_) {
    banks["vector"] = {};
    banks["predicate"] = {};
  }
}
bool EXU::legalPort(const Uop &u, int port) const {
  return port >= 0 && port < cfg_.issuePorts &&
         std::find(u.profile->allowedExuPorts.begin(),
                   u.profile->allowedExuPorts.end(),
                   port) != u.profile->allowedExuPorts.end();
}
bool EXU::canAccept(int port, bool queued) const {
  return !queued || cfg_.exqIssueInflightCapPerPort <= 0 ||
         inflight_.at(port) < cfg_.exqIssueInflightCapPerPort;
}
int64_t EXU::nextResourceIssueCycle(const Uop &u, int port) const {
  const auto &units = subExus_.at(port);
  const auto found = units.find(resourceKey(u));
  const auto target = formKey(u);
  int64_t ready = found == units.end() ? -1000000000 : found->second.readyFor(target);
  for (const auto &stage : u.profile->stages)
    if (const auto it = units.find(stage.name); it != units.end())
      ready = std::max(ready, it->second.readyFor(target) - stage.offset);
  return ready;
}
int64_t EXU::nextCompletionIssueCycle(const Uop &u, int port,
                                      int64_t cycle) const {
  const auto &reserved = completionCycles_.at(port);
  while (std::any_of(
      u.writebackBanks.begin(), u.writebackBanks.end(), [&](const auto &bank) {
        const auto &slots = reserved.at(bank);
        return slots.find(cycle + u.profile->latency) != slots.end();
      }))
    ++cycle;
  return cycle;
}
int64_t EXU::nextIssueCycle(const Uop &u, int port, bool perFu,
                            int64_t notBefore) const {
  const auto &last =
      perFu ? lastFu_.at(port).at(u.profile->fuType) : lastPort_.at(port);
  auto ready = std::max(
      {notBefore, entryCycle_.at(port) + 1, nextResourceIssueCycle(u, port)});
  if (const auto override = overrideReady_.at(port).find(formKey(u));
      override != overrideReady_.at(port).end())
    ready = std::max(ready, override->second);
  if (last.profile && (last.profile->executionResource.empty() ||
                       u.profile->executionResource.empty()))
    ready = std::max(
        ready, last.cycle + db_.initiationInterval(*last.profile, *u.profile));
  return nextCompletionIssueCycle(u, port, ready);
}
bool EXU::canIssue(const Uop &u, int port, int64_t cycle, bool queued) const {
  return legalPort(u, port) && canAccept(port, queued) &&
         cycle >=
             nextIssueCycle(u, port, !queued && !cfg_.enableCrossFuIi, cycle);
}
std::optional<int> EXU::pickPort(const Uop &u, int64_t cycle,
                                 const std::vector<bool> &used) {
  std::vector<int> candidates;
  for (int p = 0; p < cfg_.issuePorts; ++p)
    if (!used[p] && canIssue(u, p, cycle, false))
      candidates.push_back(p);
  if (candidates.empty())
    return std::nullopt;
  if (!cfg_.enableExqGreedyBalance)
    return candidates.front();
  auto minLoad = inflight_[candidates.front()];
  for (int p : candidates)
    minLoad = std::min(minLoad, inflight_[p]);
  for (int off = 0; off < cfg_.issuePorts; ++off) {
    int p = (rr_ + off) % cfg_.issuePorts;
    if (inflight_[p] == minLoad &&
        std::find(candidates.begin(), candidates.end(), p) !=
            candidates.end()) {
      rr_ = (p + 1) % cfg_.issuePorts;
      return p;
    }
  }
  return candidates.front();
}
void EXU::start(const UopPtr &u, int port, int64_t cycle, bool queued) {
  const auto doneCycle = cycle + u->profile->latency;
  auto &reserved = completionCycles_.at(port);
  if (nextCompletionIssueCycle(*u, port, cycle) != cycle)
    throw std::runtime_error("EXU completion cycle is already reserved");
  u->startCycle = cycle;
  u->doneCycle = doneCycle;
  u->exuPort = port;
  u->state = UopState::running;
  running_.push_back(u);
  for (const auto &bank : u->writebackBanks)
    reserved.at(bank).insert(doneCycle);
  ++inflight_[port];
  const auto &overrides = db_.issueOverrides(u->op, u->form);
  subExus_[port][resourceKey(*u)].start(
      cycle, db_.initiationInterval(*u->profile, *u->profile), overrides);
  for (const auto &stage : u->profile->stages)
    subExus_[port][stage.name].start(cycle, stage.offset + stage.duration, overrides);
  entryCycle_[port] = cycle;
  for (const auto &[target, gap] : overrides) {
    auto &ready = overrideReady_[port][target];
    ready = std::max(ready, cycle + gap);
  }
  if (queued || cfg_.enableCrossFuIi)
    lastPort_[port] = {cycle, u->op, u->form, u->profile};
  if (queued || !cfg_.enableCrossFuIi)
    lastFu_[port][u->profile->fuType] = {cycle, u->op, u->form, u->profile};
}
std::vector<UopPtr> EXU::finish(int64_t cycle) {
  std::vector<UopPtr> done;
  std::size_t keep = 0;
  for (std::size_t i = 0; i < running_.size(); ++i) {
    UopPtr u = std::move(running_[i]);
    if (cycle >= *u->doneCycle) {
      for (const auto &bank : u->writebackBanks)
        completionCycles_[u->exuPort].at(bank).erase(*u->doneCycle);
      --inflight_[u->exuPort];
      u->exuPort = -1;
      u->state = UopState::done;
      done.push_back(std::move(u));
    } else {
      running_[keep++] = std::move(u);
    }
  }
  running_.resize(keep);
  // The previous std::map<instId, UopPtr> iterated in ascending instId order.
  std::sort(done.begin(), done.end(), [](const UopPtr &a, const UopPtr &b) {
    return a->instId < b->instId;
  });
  return done;
}
} // namespace vfsim
