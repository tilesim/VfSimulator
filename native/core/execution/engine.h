#pragma once
#include <stdexcept>
#include "native/core/trace/writer.h"
#include "native/core/uarch/idu.h"
#include "native/core/uarch/ifu.h"
#include "native/core/uarch/lsu.h"
#include "native/core/uarch/ooo.h"
namespace vfsim {
class Engine {
public:
  Engine(const PreparedProgram &, const UarchConfig &, const ParamDB &);
  // Internal scoring-only provider; default remains full eager.
  //
  // A streamed Engine is single-run by construction: the provider is detached
  // when that run ends, so a second run cannot be served. Two misuse cases are
  // refused up front instead of silently dropping work:
  //   * a program whose instructions were materialised (the stream never reads
  //     them), and
  //   * a second run on the same Engine (run() throws before touching a queue).
  //
  // maxSlots is the fixed number of simultaneously borrowed slots the caller
  // derived from its queue configuration (0 = no fixed cap). With a fixed cap
  // the pool is a safety net: exceeding it means that derivation is wrong and
  // throws. Without one (theoretical limit mode, or a window whose bound is not
  // representable) the pool simply follows the real in-flight set: it grows by
  // the slots the IDU window actually borrows and hands released slots back, so
  // an uncapped window is never reserved up front and no fetch or dispatch
  // throttling is added to keep it small.
  void useInstructionStream(IFU::DoneFn done, IFU::FetchIntoFn fetch,
                            int32_t operandBlockSize = 0,
                            int32_t maxSlots = 0,
                            bool numericTokens = false) {
    if (!program_.instructions.empty())
      throw std::logic_error(
          "useInstructionStream requires an on-demand program: its prepared "
          "instruction vector must be empty, otherwise those instructions "
          "would be silently dropped");
    ifu_.setProvider(std::move(done), std::move(fetch));
    streamOperandBlockSize_ = operandBlockSize;
    streamNumericTokens_ = numericTokens;
    streamMaxSlots_ = maxSlots;
    // The scoring cursor hands over numeric value tokens instead of identity
    // strings; rename then keys its live-binding RAT by uint64.
    registers_.setNumericTokens(numericTokens);
    streamSingleRun_ = true;
  }
  // Detaches the on-demand provider installed by useInstructionStream and
  // leaves the single-run latch set: a streamed Engine stays spent.
  // restores the identity mode the eager program expects. The provider callbacks
  // capture caller-owned state, so every use of useInstructionStream must end
  // with this call before that state dies (runScoringStream does it in an RAII
  // guard on all exit paths).
  void clearInstructionStream() {
    ifu_.clearProvider();
    streamOperandBlockSize_ = 0;
    streamNumericTokens_ = false;
    streamMaxSlots_ = 0;
    registers_.setNumericTokens(false);
  }
  SimulationResult run(const std::filesystem::path &outDir = {},
                       int64_t maxCycles = 0);
  // Streamed scoring counters. They stay valid after clearInstructionStream():
  // the frozen compiler-side entry reads them once the scoring run returned, so
  // they are state of the run, not of the provider.
  int64_t streamIssuedInstructions() const { return streamIssued_; }
  int64_t streamLiveValueHighWater() const { return streamLiveValueHighWater_; }
  // Peak number of simultaneously borrowed stream slots, i.e. the size the pool
  // had to grow to. The pool only ever grows when every existing slot is in
  // flight, so this equals the pool capacity: a bounded configuration proves
  // slot reuse by staying below its slot bound, and an uncapped window shows
  // exactly the in-flight set it really borrowed.
  int64_t streamSlotHighWater() const { return streamSlotHighWater_; }

private:
  void reclaimStreamArena();
  using Reservation = std::array<int64_t, 5>;
  Reservation reservation(const DynamicInst &) const;
  void admit(const DynamicInst &);
  bool hasPending(int64_t seq, const std::string &cls) const;
  bool hasPendingDispatch(int64_t seq) const;
  void backendStep();
  const PreparedProgram &program_;
  const UarchConfig &cfg_;
  const ParamDB &db_;
  Registers registers_;
  SHQ shq_;
  EXU exu_;
  EXQ exq_;
  TraceRecorder trace_;
  MembarController control_;
  LSU lsu_;
  LoopControl loops_;
  IDU idu_;
  OoO ooo_;
  IFU ifu_;
  std::deque<std::pair<int64_t, const DynamicInst *>> pipe_;
  std::vector<std::unique_ptr<DynamicInst>> streamSlots_;
  std::vector<size_t> streamFreeSlots_;
  size_t lastAcquiredStreamSlot_ = 0;
  int32_t streamOperandBlockSize_ = 0;
  // Only numeric streaming may retire closed loop keys during scoring.
  bool streamNumericTokens_ = false;
  struct MemoryInfo {
    int64_t bytes = 0;
    bool special = false;
  };
  std::unordered_map<int64_t, MemoryInfo> staticMemory_;
  int32_t streamMaxSlots_ = 0;
  // Single-run latch of a streamed Engine: set when a provider is installed and
  // kept after detaching, so run() can refuse a second run up front.
  bool streamSingleRun_ = false;
  bool streamConsumed_ = false;
  // Read by the compiler-side scoring entry after the run; kept across detach.
  int64_t streamIssued_ = 0;
  int64_t streamLiveValueHighWater_ = 0;
  int64_t streamSlotHighWater_ = 0;
  std::deque<size_t> streamInFlight_;
  DynamicInst *acquireStreamSlot();
  // Returns the slot that was just acquired (the FIFO tail) to the free list.
  // Used for MEMBAR events, whose acceptance copies every field it needs, so no
  // pointer into the slot survives the call.
  void returnStreamSlotTail();
  // Number of admitted-but-unfinished instructions. Each of them is owned by
  // the LSU or SHQ queue (and later by EXQ/EXU), the expander allocates
  // instruction ids monotonically, and the halt test only asks whether the set
  // is empty, so a counter replaces the previous id->uop map.
  int64_t activeCount_ = 0;
  int64_t cycle_ = 0, lastDone_ = 0, vectorCredit_, predicateCredit_,
          shqCredit_, pendingShq_ = 0, pendingLsq_ = 0;
};
} // namespace vfsim
