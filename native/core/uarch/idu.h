#pragma once
#include "native/core/execution/loop_control.h"
#include <limits>
#include <map>
#include <set>
namespace vfsim {
class IFU;
struct AddressDependency {
  std::string stateId;
  int64_t producerInstId;
  int64_t producerDispatchCycle;
  int64_t readyCycle;
};

// Only the latest successful IDU update is needed. No LSU event or WAR readers.
class AddressStateTracker {
public:
  explicit AddressStateTracker(int64_t latency = 1) : updateLatency_(latency) {
    if (latency <= 0)
      throw std::runtime_error(
          "idu_post_update_ready_latency must be positive");
  }

  // Streamed callers hand over the borrowed view directly (pointer + count), so
  // an event never materialises its own memory-access vector.
  std::vector<AddressDependency>
  dependencies(const CanonicalMemoryAccess *accesses, size_t count) const {
    std::set<std::string> states;
    for (size_t index = 0; index < count; ++index) {
      const auto &access = accesses[index];
      if (access.addressStateId)
        states.insert(*access.addressStateId);
    }
    std::vector<AddressDependency> result;
    for (const auto &state : states)
      if (auto it = updates_.find(state); it != updates_.end())
        result.push_back(it->second);
    return result;
  }
  std::vector<AddressDependency>
  dependencies(const std::vector<CanonicalMemoryAccess> &accesses) const {
    return dependencies(accesses.data(), accesses.size());
  }

  bool canDispatch(const CanonicalMemoryAccess *accesses, size_t count,
                   int64_t cycle) const {
    for (size_t index = 0; index < count; ++index) {
      const auto &access = accesses[index];
      if (access.addressStateId) {
        const auto it = updates_.find(*access.addressStateId);
        if (it != updates_.end() && cycle < it->second.readyCycle)
          return false;
      }
    }
    return true;
  }
  bool canDispatch(const std::vector<CanonicalMemoryAccess> &accesses,
                   int64_t cycle) const {
    return canDispatch(accesses.data(), accesses.size(), cycle);
  }

  void notifyDispatch(int64_t instId,
                      const std::vector<CanonicalMemoryAccess> &accesses,
                      int64_t cycle) {
    notifyDispatch(instId, accesses.data(), accesses.size(), cycle);
  }
  void notifyDispatch(int64_t instId, const CanonicalMemoryAccess *accesses,
                      size_t count, int64_t cycle) {
    std::set<std::string> states;
    for (size_t index = 0; index < count; ++index) {
      const auto &access = accesses[index];
      if (access.addressStateId && access.updateMode == "post_update")
        states.insert(*access.addressStateId);
    }
    if (!states.empty() &&
        cycle > std::numeric_limits<int64_t>::max() - updateLatency_)
      throw std::runtime_error("Address ready_cycle exceeds int64");
    for (const auto &state : states)
      updates_.insert_or_assign(
          state,
          AddressDependency{state, instId, cycle, cycle + updateLatency_});
  }

private:
  int64_t updateLatency_;
  std::map<std::string, AddressDependency> updates_;
};
struct IDUDispatchBudget {
  int64_t freePreg = 0;
  int64_t freeShqQueue = 0;
  int64_t freeLsq = 0;
  int64_t freeShq = 0;
  int64_t issueBudget = 0;
  bool theoreticalLimitMode = false;
  bool theoreticalLimitVloopOnly = false;
  int64_t freePredicate = 32;
};

struct IDUDispatchRecord {
  int64_t cycle = 0;
  int64_t instId = 0;
  std::string op;
  std::vector<std::string> dst;
  std::vector<std::string> src;
  int64_t topBlockId = 0;
  int64_t vreg = 0;
  int64_t shqQueue = 0;
  int64_t lsq = 0;
  int64_t shq = 0;
  std::string staticInstructionId;
  std::vector<IterationIdentity> iterationPath;
  int64_t streamSeq = -1;
  std::vector<AddressDependency> addressDependencies;
  std::string event = "dispatch";
  int64_t predicatePhysFree = 0;
  std::string blockedReason = "address_state";
};

class IDU {
public:
  IDU(const UarchConfig &cfg, const ParamDB &db, LoopControl &loops,
      const ValueStorageLookup &values)
      : cfg_(cfg), loops_(loops), valueStorage_(values),
        addressStates_(cfg.iduPostUpdateReadyLatency),
        vfStartupCost_(db.isaDefaults().vfStartupCost) {}
  bool empty() const { return window_.empty(); }
  bool canAccept() const {
    return cfg_.theoreticalLimitMode ||
           static_cast<int64_t>(window_.size()) < cfg_.iduWindowWidth;
  }
  void accept(const DynamicInst &inst) {
    if (!canAccept())
      throw std::runtime_error("IDU window is full");
    owned_.push_back(inst);
    window_.push_back(&owned_.back());
  }
  void acceptBorrowed(const DynamicInst &inst) {
    if (!canAccept())
      throw std::runtime_error("IDU window is full");
    window_.push_back(&inst);
  }
  void setTraceEnabled(bool enabled) { traceEnabled_ = enabled; }
  int64_t streamValueCount() const { return streamValueCount_; }
  void registerStreamInstruction(const DynamicInst &inst) {
    for (size_t i = 0; i < inst.src.size() && i < inst.srcStorage.size(); ++i)
      if (valueStorage_.add(inst.src[i], inst.srcStorage[i])) {
        streamNames_.insert(inst.src[i]);
        ++streamValueCount_;
      }
    for (size_t i = 0; i < inst.dst.size() && i < inst.dstStorage.size(); ++i)
      if (valueStorage_.add(inst.dst[i], inst.dstStorage[i])) {
        streamNames_.insert(inst.dst[i]);
        ++streamValueCount_;
      }
  }
  void releaseStreamInstruction(const DynamicInst &inst) {
    for (size_t i = 0; i < inst.src.size() && i < inst.srcValueRelease.size(); ++i)
      if (inst.srcValueRelease[i] && streamNames_.erase(inst.src[i]) != 0) {
        valueStorage_.remove(inst.src[i]);
        --streamValueCount_;
      }
    for (size_t i = 0; i < inst.dst.size() && i < inst.dstValueKeep.size(); ++i)
      if (!inst.dstValueKeep[i] && streamNames_.erase(inst.dst[i]) != 0) {
        valueStorage_.remove(inst.dst[i]);
        --streamValueCount_;
      }
  }
  std::vector<const DynamicInst *>
  dispatchBorrowed(int64_t cycle, const IDUDispatchBudget &budget,
                   IFU *ifu = nullptr);
  std::vector<DynamicInst> dispatch(int64_t cycle,
                                    const IDUDispatchBudget &budget);
  // The ordinary API owns its pending instructions. Engine callers borrow
  // immutable PreparedProgram storage and inspect the pointer window instead.
  const std::deque<DynamicInst> &window() const { return owned_; }
  const std::deque<const DynamicInst *> &borrowedWindow() const {
    return window_;
  }
  const std::vector<IDUDispatchRecord> &dispatchLog() const {
    return dispatchLog_;
  }
  const std::vector<IDUDispatchRecord> &addressBlockLog() const {
    return addressBlockLog_;
  }
  const std::vector<IDUDispatchRecord> &resourceBlockLog() const {
    return resourceBlockLog_;
  }

private:
  const UarchConfig &cfg_;
  LoopControl &loops_;
  ValueStorageLookup valueStorage_;
  int64_t streamValueCount_ = 0;
  std::unordered_set<std::string> streamNames_;
  AddressStateTracker addressStates_;
  // Previous iteration's column streams and the most recent store dispatch.
  struct ColumnState {
    int64_t block = -1;
    std::vector<int64_t> position;
    bool sameLoop(const DynamicInst &inst) const;
    int64_t tail = -1, base = -1;
    std::vector<int64_t> current, previous;
    int64_t ready(const DynamicInst &inst, const UarchConfig &cfg) const;
    void commit(const DynamicInst &inst, int64_t cycle);
  } columns_;
  int64_t vfStartupCost_;
  std::deque<const DynamicInst *> window_;
  std::deque<DynamicInst> owned_;
  bool traceEnabled_ = true;
  std::vector<IDUDispatchRecord> dispatchLog_, addressBlockLog_,
      resourceBlockLog_;
};
} // namespace vfsim
