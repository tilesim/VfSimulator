#pragma once
#include "native/core/execution/prepare.h"
namespace vfsim {
struct VloopTraceRecord {
  int64_t topBlockId = 0;
  std::string loopId;
  std::vector<int64_t> iter;
  int64_t startCycle = 0;
};

class LoopControl {
public:
  LoopControl(const UarchConfig &, const PreparedProgram &);
  bool canDispatch(const DynamicInst &, int64_t cycle);
  void notifyDispatch(const DynamicInst &inst, int64_t cycle) {
    triggerNextVloops(inst, cycle);
    // fillBlockBoundaries only emits a level when blockClosedAt proves no later
    // instruction can carry that key, so after the reads above the exact key is
    // dead. Entering a newer top block also retires older blocks' remaining
    // state, including keyless preheaders. Trace/export/legacy skip retirement.
    if (retireKeys_)
      retireClosedKeys(inst);
  }
  const std::vector<VloopTraceRecord> &trace() const { return vloopTrace_; }
  // Live runtime scheduling entries, excluding static metadata and trace history.
  size_t retainedStateCount() const {
    return topBlockVloopStart_.size() + topBlockBodyOpenTime_.size() +
           vloopStart_.size() + bodyOpenTime_.size() + childReturn_.size() +
           blockBaseCycle_.size();
  }
  // A scored run without trace/export never reads the records back; it turns
  // them off so the vector stays empty instead of growing per loop group.
  void setTraceRecordsEnabled(bool enabled, bool retireKeys = true) {
    traceRecordsEnabled_ = enabled;
    retireKeys_ = !enabled && retireKeys;
    if (!enabled)
      vloopTrace_.clear();
  }

private:
  const UarchConfig &cfg_;
  int64_t vloopToDispatchDelay_, initialTopBlockVloopStartCycle_,
      nestedVloopInitialStartGap_, loop1MinFeedbackGap_,
      innermostIterDispatchStride_;
  int64_t totalTopBlocks_ = 1;
  std::unordered_map<int, std::vector<int64_t>> topBlockLoopBounds_;
  // Half-open block-repeat ranges share one template record; lookups resolve an
  // id inside the range instead of storing a per-row entry.
  std::map<int, PreparedRepeatBlocks> repeatTopBlocks_;
  std::unordered_set<int64_t> emptyTopBlocks_;
  const PreparedRepeatBlocks *repeatRangeAt(int64_t topBlockId) const;
  const std::vector<int64_t> &boundsFor(int64_t topBlockId) const;

  std::unordered_map<int64_t, int64_t> topBlockVloopStart_;
  std::unordered_map<int64_t, int64_t> topBlockBodyOpenTime_;
  std::unordered_map<SchedulingKey, int64_t, SchedulingKeyHash> vloopStart_;
  std::unordered_map<SchedulingKey, int64_t, SchedulingKeyHash> bodyOpenTime_;
  std::unordered_map<SchedulingKey, int64_t, SchedulingKeyHash> blockBaseCycle_;
  // A completed child returns its loop context asynchronously. Keep this
  // separate from dispatch timestamps so parent suffix work can overlap it.
  std::unordered_map<SchedulingKey, int64_t, SchedulingKeyHash> childReturn_;
  std::vector<VloopTraceRecord> vloopTrace_;
  // Defaults to true so eager, trace, export and legacy runs are unchanged.
  bool traceRecordsEnabled_ = true;
  bool retireKeys_ = false;
  // Latest block actually dispatched, not a block merely opened for lookahead.
  int64_t activeTopBlock_ = -1;
  void pushTrace(VloopTraceRecord record) {
    if (traceRecordsEnabled_)
      vloopTrace_.push_back(std::move(record));
  }
  void retireClosedKeys(const DynamicInst &inst);
  void initVloopStarts();
  std::optional<int64_t> nextNonemptyTopBlock(int64_t start) const;
  void setTopBlockVloop(int64_t topBlockId, int64_t startCycle);
  void initTopBlockNestedStarts(int64_t topBlockId, int64_t topVloopStart);
  // Opens the block of nesting `level` identified by `iters` (one iteration
  // number per enclosing level, outermost first) and the first block of every
  // deeper level, each one nested_vloop_initial_start_gap after its parent.
  // Levels 0..2 reproduce the historical three-level wiring; deeper levels use
  // the same rule (they were never opened before, so every instruction of a
  // >=4-deep nest stayed blocked in canDispatch).
  void openNestedChain(int64_t topBlockId, std::vector<int64_t> iters,
                       int64_t startCycle, int64_t level,
                       const std::vector<int64_t> &bounds);

  SchedulingKey keyFromNormalized(const std::string &text) const;
  SchedulingKey makeKey(int64_t topBlockId, const std::string &loopId,
                      const std::vector<int64_t> &iters) const;
  std::optional<SchedulingKey>
  normalizeBlockKey(const std::pair<std::string, std::vector<int64_t>> &raw,
                    int64_t topBlockId) const;
  std::optional<SchedulingKey>
  currentInnerBlockKey(const DynamicInst &inst) const;

  void triggerNextVloops(const DynamicInst &inst, int64_t cycle);
};
} // namespace vfsim
