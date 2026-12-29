// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/core/uarch/idu.h"
#include "native/core/uarch/ifu.h"
#include <algorithm>
namespace vfsim {
namespace {
bool hasThreeSources(const DynamicInst &inst, const ValueStorageLookup &values) {
  // Count operand positions per register file, including repeated reads.
  const auto stored = inst.srcStorageCount();
  const auto count = std::max(stored, inst.src.size());
  if (count < 3)
    return false;
  size_t vectors = 0, predicates = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto storage =
        i < stored ? inst.srcStorageAt(i) : values.storageOf(inst.src[i]);
    if (storage == ValueStorageKind::Register)
      ++vectors;
    else if (storage == ValueStorageKind::PredicateRegister)
      ++predicates;
  }
  return vectors >= 3 || predicates >= 3;
}
} // namespace

// A new row (or top block) starts a fresh address stream.
bool IDU::ColumnState::sameLoop(const DynamicInst &inst) const {
  const auto &it = inst.iterStack;
  return block == inst.topBlockId && !it.empty() &&
         it.size() == position.size() &&
         std::equal(it.begin(), it.end() - 1, position.begin());
}

// Anchor updates to the previous iteration's closing store dispatch.
// Repeated dispatch attempts must not start the forwarding delay again.
int64_t IDU::ColumnState::ready(const DynamicInst &inst,
                                const UarchConfig &cfg) const {
  if (!sameLoop(inst) || inst.iterStack.back() == 0)
    return 0;
  const auto iter = inst.iterStack.back();
  const bool advancing = iter == position.back() + 1;
  if (!advancing && iter != position.back())
    return 0;
  const auto anchor = advancing ? tail : base;
  const auto &keys = advancing ? current : previous;
  if (anchor < 0 || keys.empty())
    return 0;
  // Independent offsets share update slots. Vector dispatch can resume
  // in the last batch's cycle, subject to each consumer's dependency.
  const int64_t last = static_cast<int64_t>(keys.size()) - 1;
  const int64_t front = anchor + last / cfg.iduOffsetUpdateWidth;
  const auto k = std::find(keys.begin(), keys.end(), inst.offsetUpdateId);
  if (k == keys.end())
    return front;
  // Estimate update order from reversed first use. The backend may choose
  // another order. The first consumer cannot be bypassed by later loads.
  const int64_t slot = last - std::distance(keys.begin(), k);
  const int64_t updateCycle = anchor + slot / cfg.iduOffsetUpdateWidth;
  return std::max(front, updateCycle + cfg.iduOffsetReadyLatency);
}
void IDU::ColumnState::commit(const DynamicInst &inst, int64_t cycle) {
  const auto &it = inst.iterStack;
  if (it.empty()) {
    block = -1;
    return;
  }
  if (block != inst.topBlockId || position != it) {
    const bool advance = sameLoop(inst) && it.back() == position.back() + 1;
    previous.clear();
    if (advance)
      previous.swap(current);
    base = advance ? tail : -1;
    current.clear();
    block = inst.topBlockId;
    position = it;
  }
  tail = inst.opText() == "VSTS" ? cycle : -1;
  const auto id = inst.offsetUpdateId;
  if (id && std::find(current.begin(), current.end(), id) == current.end())
    current.push_back(id);
}

std::vector<const DynamicInst *>
IDU::dispatchBorrowed(int64_t cycle, const IDUDispatchBudget &budget, IFU *ifu) {
  if (window_.empty())
    return {};

  const int64_t dispatchStartGate =
      std::max<int64_t>(0, vfStartupCost_ - cfg_.iduDispatchStartAdvance);
  if (cycle < dispatchStartGate)
    return {};

  int64_t credits =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freePreg;
  int64_t predicateCredits = budget.theoreticalLimitMode ? 1000000000000000000LL
                                                         : budget.freePredicate;
  int64_t shqQueueFree =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freeShqQueue;
  int64_t lsqFree =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freeLsq;
  int64_t shqFree =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freeShq;
  const int64_t issueBudget = budget.theoreticalLimitMode
                                  ? static_cast<int64_t>(window_.size())
                                  : budget.issueBudget;

  std::vector<const DynamicInst *> dispatched;
  std::vector<std::vector<AddressDependency>> addressDependencies;
  dispatched.reserve(static_cast<size_t>(
      std::max<int64_t>(0, std::min<int64_t>(issueBudget, window_.size()))));

  if (shqQueueFree <= 0 && lsqFree <= 0)
    return {};
  if (cfg_.globalShqPregGate && (credits <= 0 || shqFree <= 0))
    return {};

  for (const auto *pointer : window_) {
    const auto &inst = *pointer;
    if (static_cast<int64_t>(dispatched.size()) >= issueBudget)
      break;

    if (!loops_.canDispatch(inst, cycle) ||
        (ifu && !ifu->canSupply(inst, cycle, cfg_)))
      break;
    const bool isLoad = inst.opClassText() == "LOAD";
    const bool isStore = inst.opClassText() == "STORE";
    if (isLoad) {
      if (lsqFree <= 0)
        break;
    } else if (isStore) {
      if (lsqFree <= 0 || shqFree <= 0)
        break;
    } else {
      if (shqQueueFree <= 0 || shqFree <= 0)
        break;
    }

    int64_t dstCount = inst.vectorDestCount;
    int64_t predicateCount = inst.predicateDestCount;
    if (dstCount < 0) {
      dstCount = predicateCount = 0;
      for (size_t i = 0; i < inst.dst.size(); ++i) {
        const auto storage =
            i < inst.dstStorageCount()
                ? inst.dstStorageAt(i)
                : valueStorage_.storageOf(inst.dst[i]);
        if (storage == ValueStorageKind::Register)
          ++dstCount;
        else if (storage == ValueStorageKind::PredicateRegister)
          ++predicateCount;
      }
    }
    const bool split = !budget.theoreticalLimitMode &&
                       (dstCount + predicateCount >= 2 ||
                        hasThreeSources(inst, valueStorage_));
    // A split needs two slots. A single-wide IDU can issue it alone.
    if (split && !dispatched.empty() &&
        static_cast<int64_t>(dispatched.size()) + 2 > issueBudget)
      break;
    if (credits < dstCount || predicateCredits < predicateCount) {
      if (traceEnabled_) {
        IDUDispatchRecord record;
        record.cycle = cycle;
        record.instId = inst.instId;
        record.op = inst.opText();
        record.staticInstructionId = inst.staticInstructionId;
        record.iterationPath = inst.iterationPath;
        record.streamSeq = inst.streamSeq;
        record.event = "blocked";
        record.blockedReason =
            credits < dstCount ? "vector_credit" : "predicate_credit";
        record.vreg = credits;
        record.predicatePhysFree = predicateCredits;
        resourceBlockLog_.push_back(std::move(record));
      }
      break;
    }

    const auto dependencies =
        traceEnabled_ ? addressStates_.dependencies(inst.memoryAccessData(),
                                       inst.memoryAccessCount())
                      : std::vector<AddressDependency>{};
    if (!addressStates_.canDispatch(inst.memoryAccessData(),
                                  inst.memoryAccessCount(), cycle)) {
      if (traceEnabled_) {
        IDUDispatchRecord record;
        record.cycle = cycle;
        record.instId = inst.instId;
        record.op = inst.opText();
        record.staticInstructionId = inst.staticInstructionId;
        record.iterationPath = inst.iterationPath;
        record.streamSeq = inst.streamSeq;
        record.addressDependencies = dependencies;
        record.event = "blocked";
        addressBlockLog_.push_back(std::move(record));
      }
      break;
    }

    if (!budget.theoreticalLimitMode && !budget.theoreticalLimitVloopOnly) {
      if (cycle < columns_.ready(inst, cfg_)) {
        if (traceEnabled_) {
          IDUDispatchRecord r;
          r.cycle = cycle;
          r.instId = inst.instId;
          r.op = inst.opText();
          r.streamSeq = inst.streamSeq;
          r.staticInstructionId = inst.staticInstructionId;
          r.iterationPath = inst.iterationPath;
          r.event = "blocked";
          r.blockedReason = "column_address_ready";
          resourceBlockLog_.push_back(std::move(r));
        }
        break;
      }
      columns_.commit(inst, cycle);
    }
    // Commit in program order, including a boundary inside one dispatch batch.
    if (ifu)
      ifu->onDispatch(inst, cycle, cfg_);
    dispatched.push_back(pointer);
    addressStates_.notifyDispatch(inst.instId, inst.memoryAccessData(),
                                    inst.memoryAccessCount(), cycle);
    if (traceEnabled_)
      addressDependencies.push_back(dependencies);
    credits -= dstCount;
    predicateCredits -= predicateCount;
    if ((isLoad || isStore)) {
      --lsqFree;
      if (isStore)
        --shqFree;
    } else if ((!isLoad && !isStore)) {
      --shqQueueFree;
      --shqFree;
    }
    if (split)
      break; // Close this dispatch group, keeping one backend instruction.
  }

  credits =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freePreg;
  predicateCredits = budget.theoreticalLimitMode ? 1000000000000000000LL
                                                 : budget.freePredicate;
  shqQueueFree =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freeShqQueue;
  lsqFree =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freeLsq;
  shqFree =
      budget.theoreticalLimitMode ? 1000000000000000000LL : budget.freeShq;
  size_t dispatchIndex = 0;
  for (const auto *pointer : dispatched) {
    const auto &inst = *pointer;
    window_.pop_front();
    if (traceEnabled_) {
      dispatchLog_.push_back(IDUDispatchRecord{
          cycle,
          inst.instId,
          inst.op,
          inst.dst,
          inst.src,
          inst.topBlockId,
          credits,
          shqQueueFree,
          lsqFree,
          shqFree,
          inst.staticInstructionId,
          inst.iterationPath,
          inst.streamSeq,
          addressDependencies[dispatchIndex++],
      });
      dispatchLog_.back().predicatePhysFree = predicateCredits;
    }
    loops_.notifyDispatch(inst, cycle);
  }

  return dispatched;
}

std::vector<DynamicInst> IDU::dispatch(int64_t cycle,
                                       const IDUDispatchBudget &budget) {
  const auto pointers = dispatchBorrowed(cycle, budget);
  std::vector<DynamicInst> result;
  result.reserve(pointers.size());
  for (const auto *inst : pointers) {
    result.push_back(*inst);
    if (!owned_.empty() && inst == &owned_.front())
      owned_.pop_front();
  }
  return result;
}

} // namespace vfsim
