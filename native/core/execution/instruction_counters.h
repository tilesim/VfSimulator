#pragma once
// Instruction-class counters used by the compiler's model selection.
//
// Derived from the SAME post-LICM static graph the scoring plan is built from
// (prepareScoringStreamWithCounters): no second LICM runs, and the run surface
// does not grow because this is a static walk over the layout already in hand.
#include <cstdint>
#include <vector>

#include "native/api/common/schema.h"

namespace vfsim {

struct PreparedProgram;

// The five fields the compiler's model-selection formula consumes. They are
// trip-weighted: a body instruction inside a loop counts once per iteration, so
// these are counts of the emitted dynamic stream, not static occurrences.
struct InstructionCounters {
  int64_t horizontalReductions = 0;  // VCADD/VCMIN/VCMAX, trip-weighted
  int64_t loopLoads = 0;             // VLDS/PLDS inside >=1 loop, trip-weighted
  int64_t predicateSets = 0;         // PSET_B8/B16/B32, trip-weighted
  int64_t vectorDups = 0;            // VDUP/VDUPS, trip-weighted
  int64_t loopVectorDups = 0;        // VDUP/VDUPS inside >=1 loop
};

// Counts over a post-LICM context. ok reports whether every loop count could be
// resolved and no product overflowed; on failure the counters are zeroed and ok
// is false, so the caller must refuse the streamed answer instead of publishing
// zeros.
InstructionCounters countInstructionCounters(
    const CanonicalVfInfo &model,
    const std::vector<CanonicalNode> &postLicmContext, bool *ok);

// Oracle: the eager engine's own predicate over the materialised instruction
// vector (the same five fields the compiler selection formula consumes). The
// regression uses it to prove the streamed counters are exact.
InstructionCounters countMaterialisedInstructionCounters(
    const PreparedProgram &program);

} // namespace vfsim
