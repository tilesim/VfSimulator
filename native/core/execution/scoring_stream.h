#pragma once
#include <memory>

#include "native/core/execution/cursor.h"
#include "native/core/execution/instruction_counters.h"
#include "native/core/execution/prepare.h"

namespace vfsim {

class Engine;
struct SimulationResult;

// Normal no-trace scoring entry point for the streamed engine path.
//
// One LICM rewrite, one static metadata build (no dynamic instruction, operand
// id or per-instance value materialisation) and one cursor over the very same
// post-LICM context. The instruction stream is produced on demand by the
// cursor; nothing in the program grows with the dynamic event count.
struct ScoringStream {
  PreparedProgram program;
  std::unique_ptr<CanonicalCursor> cursor;
  // Exact dynamic event total derived from the static graph (-1 when the count
  // overflowed int64, in which case the provider peeks one event ahead).
  int64_t eventCount = -1;
  int64_t fetched = 0;
  int64_t prefetches = 0;
  // Non-empty when this shape cannot be streamed at all (a cursor decline,
  // i.e. a program the on-demand lowering cannot cover): the caller must run the
  // eager path for this program. Resource configuration never declines: a
  // window without a fixed cap streams through the on-demand pool instead.
  const char *declineReason = "";
  // Upper bound on simultaneous in-flight stream slots, derived from the queue
  // configuration, or 0 when the configuration has no representable fixed bound
  // (theoretical limit mode lifts the IDU window cap, and window + width*delay
  // can exceed int32). The Engine enforces a positive bound (a breach means the
  // bound is wrong, not that the program is unsupported) and grows or reuses the
  // pool on demand when there is none.
  int32_t slotBound = 0;
  // Diagnostic lowering split, filled only when VFSIM_PROFILE_LOWERING is on.
  LoweringProfile loweringProfile;
};

ScoringStream prepareScoringStream(const CanonicalVfInfo &, const ParamDB &,
                                   const UarchConfig &);

// Same plan construction, plus the compiler-selection counters derived from the
// VERY SAME post-LICM context this plan is built from: no second LICM, no
// dynamic stream pre-scan, and no extra work when counters is null. ok reports
// whether every trip count resolved without overflow; when it is false the
// caller must refuse the streamed answer instead of publishing zero counters.
ScoringStream prepareScoringStreamWithCounters(const CanonicalVfInfo &,
                                               const ParamDB &,
                                               const UarchConfig &,
                                               InstructionCounters *counters,
                                               bool *ok = nullptr);

// Slot bound implied by the queue configuration: every structure that can hold
// a borrowed streamed instruction contributes its capacity. Returns 0 when the
// configuration has no fixed bound to enforce: theoreticalLimitMode removes the
// IDU window cap (IDU::canAccept ignores iduWindowWidth there), and the
// window + width*delay arithmetic can exceed int32. 0 is not a refusal; it tells
// the Engine to let the pool follow the real in-flight set instead of reserving.
int32_t scoringStreamSlotBound(const UarchConfig &);

// Attaches the on-demand provider to an Engine constructed from
// plan.program and runs it. fetch() lowers straight into the Engine's stream
// slot; done() is exact (static event total, or a one-event peek).
SimulationResult runScoringStream(ScoringStream &plan, Engine &engine,
                                  int64_t maxCycles);

// Feature switch for callers that keep both paths compiled: the default is the
// eager preparation (prepareProgram). Enabling this routes the normal no-trace
// scoring path through prepareScoringStream/runScoringStream.
bool scoringStreamEnabled();
void setScoringStreamEnabled(bool enabled);

} // namespace vfsim
