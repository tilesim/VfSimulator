// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/core/params/database.h"
#include "native/api/common/instruction_catalog.h"
#include "native/core/params/fallback.h"
#include "native/core/params/loader.h"
#include "native/core/params/resources.h"
#include <algorithm>
#include <cctype>
#include <stdexcept>
namespace vfsim {
namespace {

std::string qualifyOp(const std::string &op, const std::string &form) {
  return form.empty() ? op : op + "." + form;
}

std::string upper(std::string value) {
  std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

std::string warningKey(const std::string &kind,
                       const std::map<std::string, json::Value> &fields) {
  std::string key = kind;
  for (const auto &[k, v] : fields)
    if (k != "used_defaults" && k != "sample_inst_ids")
      key += "|" + k + "=" + json::stringify(v);
  return key;
}

} // namespace
ParamDB::ParamDB(std::filesystem::path baseDir)
    : ParamDB(std::make_shared<const ParamBundle>(
          loadParameters(resolveBaseDir(std::move(baseDir))))) {}

ParamDB::ParamDB(std::shared_ptr<const ParamBundle> parameters)
    : bundle_(std::move(parameters)) {
  if (!bundle_)
    throw std::invalid_argument("ParamDB requires a parameter bundle");
}
const InstructionProfile &ParamDB::inst(const std::string &op,
                                        const std::string &form,
                                        const std::string &instructionClass,
                                        const std::string &memoryMode) const {
  const std::string canonical = upper(op);
  const std::string key = canonical + "\x1f" + form + "\x1f" +
                          instructionClass + "\x1f" + memoryMode;
  auto it = profileCache_.find(key);
  if (it != profileCache_.end())
    return it->second;
  auto profile = computeInst(canonical, form);
  if (auto modes = bundle_->memoryModeLatency.find(canonical);
      modes != bundle_->memoryModeLatency.end())
    if (auto latency = modes->second.find(memoryMode);
        latency != modes->second.end())
      profile.latency = latency->second;
  if (auto modes = bundle_->storeModeTiming.find(canonical);
      modes != bundle_->storeModeTiming.end()) {
    if (auto it = modes->second.find(memoryMode); it != modes->second.end()) {
      profile.lsuIssueInterval = it->second.issueInterval;
      profile.ubWriteBeats = it->second.beats;
      profile.storeSetupCycles = it->second.setupCycles;
    }
  }
  if (!instructionClass.empty())
    profile.opClass = instructionClass;
  if (profile.opClass != "COMPUTE")
    profile.executionResource.clear();
  if (profile.resolvedForm.empty())
    profile.resolvedForm = form;
  if (profile.fuType.empty())
    profile.fuType = "ALU";
  profile.allowedExuPorts = profile.dispatchExu == "EXU0_ONLY"
                                ? std::vector<int>{0}
                                : std::vector<int>{0, 1};
  profile.opcode = canonical;
  profile.form = form;
  profile.cacheId = static_cast<uint32_t>(profileCache_.size());
  return profileCache_.emplace(key, std::move(profile)).first->second;
}
std::filesystem::path ParamDB::resolveBaseDir(std::filesystem::path baseDir) {
  if (baseDir.empty())
    return std::filesystem::weakly_canonical(
        std::filesystem::absolute(std::filesystem::path(VFSIM_SOURCE_ROOT)));
  return std::filesystem::weakly_canonical(
      std::filesystem::absolute(std::move(baseDir)));
}

bool ParamDB::hasInst(const std::string &op, const std::string &dtype) const {
  const auto opIt = bundle_->isa.find(op);
  if (opIt == bundle_->isa.end())
    return false;
  for (const std::string &candidate : param_fallback::formCandidates(dtype)) {
    if (opIt->second.find(candidate) != opIt->second.end())
      return true;
  }
  return false;
}

InstructionProfile ParamDB::computeInst(const std::string &op,
                                        const std::string &dtype) const {
  const auto opIt = bundle_->isa.find(op);
  if (opIt == bundle_->isa.end())
    return fallbackInst(op, dtype, false);
  const auto dtypeIt = opIt->second.find(dtype);
  if (dtypeIt != opIt->second.end())
    return dtypeIt->second;
  const std::string compatible = param_fallback::compatibleForm(dtype);
  if (!compatible.empty()) {
    const auto compatibleIt = opIt->second.find(compatible);
    if (compatibleIt != opIt->second.end()) {
      recordWarningOnce(
          "compatible_isa_form_fallback",
          {{"op", op}, {"requested_form", dtype}, {"used_form", compatible}});
      return compatibleIt->second;
    }
  }
  return fallbackInst(op, dtype, true);
}

void ParamDB::recordWarning(const std::string &kind,
                            std::map<std::string, json::Value> fields) const {
  const std::lock_guard<std::mutex> lock(warningsMutex_);
  const std::string key = warningKey(kind, fields);
  auto it = warnings_.find(key);
  if (it != warnings_.end()) {
    it->second.count += 1;
    return;
  }
  ModelWarning warning;
  warning.kind = kind;
  warning.fields = std::move(fields);
  warning.count = 1;
  warnings_.emplace(key, std::move(warning));
  warningOrder_.push_back(key);
}

std::vector<ModelWarning> ParamDB::warnings() const {
  const std::lock_guard<std::mutex> lock(warningsMutex_);
  std::vector<ModelWarning> out;
  out.reserve(warnings_.size());
  for (const auto &key : warningOrder_)
    out.push_back(warnings_.at(key));
  auto field = [](const ModelWarning &w, const char *name) {
    const auto it = w.fields.find(name);
    return it == w.fields.end() ? std::string{} : it->second.asString();
  };
  std::stable_sort(out.begin(), out.end(), [&](const auto &a, const auto &b) {
    return std::make_tuple(a.kind, field(a, "op"), field(a, "form")) <
           std::make_tuple(b.kind, field(b, "op"), field(b, "form"));
  });
  return out;
}

void ParamDB::recordWarningOnce(
    const std::string &kind, std::map<std::string, json::Value> fields) const {
  const std::lock_guard<std::mutex> lock(warningsMutex_);
  const std::string key = warningKey(kind, fields);
  if (warnings_.find(key) != warnings_.end())
    return;
  warnings_.emplace(key, ModelWarning{kind, std::move(fields), 1});
  warningOrder_.push_back(key);
}

int64_t ParamDB::forwardingCycles(const InstructionProfile &prod,
                                  const InstructionProfile &cons) const {
  const uint64_t key = (uint64_t(prod.cacheId) << 32) | cons.cacheId;
  const auto it = profileForwardingCache_.find(key);
  if (it != profileForwardingCache_.end())
    return it->second;
  const auto result =
      forwardingCycles(prod.opcode, prod.form, cons.opcode, cons.form);
  profileForwardingCache_.emplace(key, result);
  return result;
}
int64_t ParamDB::initiationInterval(const InstructionProfile &prev,
                                    const InstructionProfile &cur) const {
  const uint64_t key = (uint64_t(prev.cacheId) << 32) | cur.cacheId;
  const auto it = profileIiCache_.find(key);
  if (it != profileIiCache_.end())
    return it->second;
  const auto result =
      initiationInterval(prev.opcode, prev.form, cur.opcode, cur.form);
  profileIiCache_.emplace(key, result);
  return result;
}
int64_t ParamDB::forwardingCycles(const std::string &prod,
                                  const std::string &prodForm,
                                  const std::string &cons,
                                  const std::string &consForm) const {
  // Look up with references to avoid allocating strings on the hot path.
  const auto key = std::tie(prod, prodForm, cons, consForm);
  const auto it = forwardingCache_.find(key);
  if (it != forwardingCache_.end())
    return it->second;
  const auto store = computeStoreForwarding(*bundle_, inst(prod, prodForm),
                                            inst(cons, consForm));
  const int64_t cycles =
      store ? *store : computeForwardingCycles(prod, prodForm, cons, consForm);
  forwardingCache_.emplace(key, cycles);
  return cycles;
}

int64_t ParamDB::computeForwardingCycles(const std::string &prod,
                                         const std::string &prodForm,
                                         const std::string &cons,
                                         const std::string &consForm) const {
  for (const auto &candidate :
       param_fallback::pairKeyCandidates(prod, prodForm, cons, consForm)) {
    const auto row = bundle_->forwardingOverrides.find(candidate.producer);
    if (row != bundle_->forwardingOverrides.end()) {
      const auto found = row->second.find(candidate.consumer);
      if (found != row->second.end()) {
        if (candidate.usedCompatible)
          recordWarningOnce("compatible_forwarding_pair_fallback",
                            {{"producer", qualifyOp(prod, prodForm)},
                             {"consumer", qualifyOp(cons, consForm)},
                             {"used_producer", candidate.producer},
                             {"used_consumer", candidate.consumer}});
        return found->second;
      }
    }
  }
  const auto *spec = defaultInstructionCatalog().lookup(prod);
  if (spec && !spec->forwardingOpcode.empty()) {
    const auto producer =
        bundle_->forwardingByForm.find(qualifyOp(prod, prodForm));
    if (producer != bundle_->forwardingByForm.end()) {
      const auto consumer = producer->second.find(qualifyOp(cons, consForm));
      if (consumer != producer->second.end())
        return std::max<int64_t>(0, consumer->second);
    }
    return forwardingCycles(spec->forwardingOpcode, prodForm, cons, consForm);
  }
  const std::string requestedProd = qualifyOp(prod, prodForm);
  const std::string requestedCons = qualifyOp(cons, consForm);
  for (const auto &candidate :
       param_fallback::pairKeyCandidates(prod, prodForm, cons, consForm)) {
    const auto prodIt = bundle_->forwardingByForm.find(candidate.producer);
    if (prodIt != bundle_->forwardingByForm.end()) {
      const auto consIt = prodIt->second.find(candidate.consumer);
      if (consIt != prodIt->second.end()) {
        if (candidate.usedCompatible) {
          recordWarningOnce("compatible_forwarding_pair_fallback",
                            {{"producer", requestedProd},
                             {"consumer", requestedCons},
                             {"used_producer", candidate.producer},
                             {"used_consumer", candidate.consumer}});
        }
        return std::max<int64_t>(0, consIt->second);
      }
    }
  }
  const auto defaults = bundle_->forwardingByForm.find(requestedProd);
  if (defaults != bundle_->forwardingByForm.end()) {
    const auto wildcard = defaults->second.find("*");
    if (wildcard != defaults->second.end())
      return std::max<int64_t>(0, wildcard->second);
  }
  const auto &producerProfile = inst(prod, prodForm),
             &consumerProfile = inst(cons, consForm);
  if (const auto derived =
          forwardingInterval(*bundle_, producerProfile, consumerProfile)) {
    if (prodForm != producerProfile.resolvedForm ||
        consForm != consumerProfile.resolvedForm)
      recordWarningOnce(
          "compatible_forwarding_pair_fallback",
          {{"producer", requestedProd},
           {"consumer", requestedCons},
           {"used_producer", qualifyOp(prod, producerProfile.resolvedForm)},
           {"used_consumer", qualifyOp(cons, consumerProfile.resolvedForm)}});
    return *derived;
  }
  const InstructionProfile &prodCfg = inst(prod, prodForm);
  const InstructionProfile &consCfg = inst(cons, consForm);
  const bool lsuDefault =
      prodCfg.opClass == "LOAD" && consCfg.opClass == "STORE";
  const int64_t value = param_fallback::missingForwarding(
      prodCfg, consCfg, bundle_->forwardingDefaultOffset,
      bundle_->loadStoreForwardingInterval);
  recordWarningOnce(
      "missing_forwarding_pair",
      {{"producer", qualifyOp(prod, prodForm)},
       {"consumer", qualifyOp(cons, consForm)},
       {"producer_latency", prodCfg.latency},
       {"used_default", value},
       {"rule", lsuDefault ? "load_store_default"
                           : "producer_latency_minus_default_offset"}});
  return value;
}

int64_t ParamDB::initiationInterval(const std::string &prev,
                                    const std::string &prevForm,
                                    const std::string &cur,
                                    const std::string &curForm) const {
  const auto key = std::tie(prev, prevForm, cur, curForm);
  if (auto it = iiCache_.find(key); it != iiCache_.end())
    return it->second;
  const auto cache = [&](int64_t cycles) {
    iiCache_.emplace(key, cycles);
    return cycles;
  };
  const std::string requestedPrev = qualifyOp(prev, prevForm);
  const std::string requestedCur = qualifyOp(cur, curForm);
  for (const auto &candidate :
       param_fallback::pairKeyCandidates(prev, prevForm, cur, curForm)) {
    const auto row = bundle_->iiOverrides.find(candidate.producer);
    if (row != bundle_->iiOverrides.end()) {
      const auto found = row->second.find(candidate.consumer);
      if (found != row->second.end()) {
        if (candidate.usedCompatible)
          recordWarningOnce("compatible_ii_pair_fallback",
                            {{"prev", requestedPrev},
                             {"cur", requestedCur},
                             {"used_prev", candidate.producer},
                             {"used_cur", candidate.consumer}});
        return cache(found->second);
      }
    }
  }
  for (const auto &candidate :
       param_fallback::pairKeyCandidates(prev, prevForm, cur, curForm)) {
    const auto prevIt =
        bundle_->initiationIntervalByForm.find(candidate.producer);
    if (prevIt != bundle_->initiationIntervalByForm.end()) {
      const auto curIt = prevIt->second.find(candidate.consumer);
      if (curIt != prevIt->second.end()) {
        if (candidate.usedCompatible) {
          recordWarningOnce("compatible_ii_pair_fallback",
                            {{"prev", requestedPrev},
                             {"cur", requestedCur},
                             {"used_prev", candidate.producer},
                             {"used_cur", candidate.consumer}});
        }
        return cache(std::max<int64_t>(1, curIt->second));
      }
    }
  }
  const auto &previousProfile = inst(prev, prevForm),
             &currentProfile = inst(cur, curForm);
  if (const auto derived =
          issueInterval(*bundle_, previousProfile, currentProfile)) {
    if (prevForm != previousProfile.resolvedForm ||
        curForm != currentProfile.resolvedForm)
      recordWarningOnce(
          "compatible_ii_pair_fallback",
          {{"prev", requestedPrev},
           {"cur", requestedCur},
           {"used_prev", qualifyOp(prev, previousProfile.resolvedForm)},
           {"used_cur", qualifyOp(cur, currentProfile.resolvedForm)}});
    return cache(*derived);
  }
  const InstructionProfile &prevCfg = inst(prev, prevForm);
  const InstructionProfile &curCfg = inst(cur, curForm);
  const int64_t value = param_fallback::missingII(
      prevCfg, curCfg, bundle_->initiationIntervalDefault,
      bundle_->writebackCollisionPenalty);
  recordWarningOnce("missing_ii_pair",
                    {{"prev", qualifyOp(prev, prevForm)},
                     {"cur", qualifyOp(cur, curForm)},
                     {"prev_latency", prevCfg.latency},
                     {"cur_latency", curCfg.latency},
                     {"used_default", value},
                     {"rule", prevCfg.latency - curCfg.latency ==
                                      bundle_->initiationIntervalDefault
                                  ? "latency_delta_equals_default_interval"
                                  : "default_interval"}});
  return cache(value);
}

const std::unordered_map<std::string, int64_t> &
ParamDB::issueOverrides(const std::string &op, const std::string &form) const {
  const auto &profile = inst(op, form);
  const auto found =
      bundle_->iiOverrides.find(qualifyOp(upper(op), profile.resolvedForm));
  static const std::unordered_map<std::string, int64_t> empty;
  return found == bundle_->iiOverrides.end() ? empty : found->second;
}

} // namespace vfsim
