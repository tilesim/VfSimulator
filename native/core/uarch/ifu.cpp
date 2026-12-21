// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
#include "native/core/uarch/ifu.h"
#include <algorithm>

namespace vfsim {
namespace {
bool enabled(const UarchConfig &cfg) {
  return cfg.ifuLoopRefetchLatency > 0 && !cfg.theoreticalLimitMode &&
         !cfg.theoreticalLimitVloopOnly;
}
} // namespace

bool IFU::canSupply(const DynamicInst &inst, int64_t cycle,
                    const UarchConfig &cfg) const {
  const auto &next = inst.iterStack;
  // Only a back edge of the same innermost scheduled loop needs refetch.
  // Outer transitions and top-block changes are handled by LoopControl.
  if (!enabled(cfg) || bodySize_ <= cfg.ifuLoopBufferSize ||
      block_ != inst.topBlockId || next.empty() || next.size() != iteration_.size() ||
      next.back() <= 0 || next.back() - 1 != iteration_.back() ||
      !std::equal(next.begin(), next.end() - 1, iteration_.begin()))
    return true;

  const auto batches = [&](int64_t n) {
    return n == 0 ? int64_t{0} : 1 + (n - 1) / cfg.iduIssueWidth;
  };
  // Backpressure in the prefix shifts the next supply time. The last W
  // instructions can drain concurrently with the redirect and refill.
  const int64_t prefix = bodySize_ - static_cast<int64_t>(tailCycles_.size());
  const int64_t late = prefix == 0 ? 0 : std::max<int64_t>(
      0, prefixCycle_ - firstCycle_ + 1 - batches(prefix));
  return cycle - firstCycle_ - late - batches(bodySize_) >=
         cfg.ifuLoopRefetchLatency;
}

void IFU::onDispatch(const DynamicInst &inst, int64_t cycle,
                     const UarchConfig &cfg) {
  if (!enabled(cfg))
    return;
  if (inst.iterStack.empty() || block_ != inst.topBlockId ||
      iteration_ != inst.iterStack) {
    block_ = inst.topBlockId;
    iteration_ = inst.iterStack;
    firstCycle_ = cycle;
    bodySize_ = 0;
    tailCycles_.clear();
  }
  if (iteration_.empty())
    return;
  ++bodySize_;
  tailCycles_.push_back(cycle);
  if (static_cast<int64_t>(tailCycles_.size()) > cfg.ifuRefetchOverlapInstructions) {
    prefixCycle_ = tailCycles_.front();
    tailCycles_.pop_front();
  }
}
} // namespace vfsim
