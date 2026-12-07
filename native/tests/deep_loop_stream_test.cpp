// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
//
// Deep loop-nesting regression for the streamed scoring route.
//
// The lifetime plan used to spell the enclosing loop path in a fixed four-slot
// array (StaticInstructionInfo, the identity key, the event key and the builder
// frame stack), so a legal program nested deeper than four loops could not be
// streamed at all. The representation now allocates by structural depth: a flat
// loop-path store for static instructions, a flat representative-coordinate pool
// for event keys, and one frame array sized from the shape once.
//
// This test proves the deep route through the real scoring entry, not through an
// eager fallback:
//   * the streamed route is selected (scoringMode == "scoring") and runs for
//     five, six, eight and sixteen nested loops,
//   * cycles, vfEndCycle, linearInstCount and the exact event total match the
//     eager preparation,
//   * every streamed instruction carries exactly the eager lifetime bits
//     (srcValueRelease followed by dstValueKeep, event by event), which is the
//     "last use" contract the Engine consumes,
//   * the published plan's structural depth, representative exactness,
//     abstract event count and lifetime digest match the eager stream, and
//   * the one remaining resource boundary (the 200000 abstract-event cap for a
//     large representative cross product) declines with a precise reason
//     instead of running with different bits.
//
// The programs themselves are ordinary canonical IR and are built by the
// parametric models in deep_stream_models.h.
#include "native/api/input_api.h"
#include "native/core/execution/cursor.h"
#include "native/core/execution/cursor_lifetime.h"
#include "native/core/execution/instruction.h"
#include "native/core/execution/optimization.h"
#include "native/core/execution/prepare.h"
#include "native/core/execution/scoring_stream.h"
#include "native/core/params/database.h"
#include "native/core/params/uarch.h"
#include "native/core/simulator.h"
#include "deep_stream_models.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

// flat: the load family (extraAdd appends a compute at every level); otherwise
// the carried-accumulator family. counts[0] is the outermost loop. depth is the
// structural loop nesting; exact says the plan enumerates every representative
// group, so its abstract stream must equal the eager stream event for event
// (including the lifetime digest).
struct FixtureCase {
  const char *name;
  bool flat;
  bool extraAdd;
  std::vector<int64_t> counts;
  size_t depth;
  bool exact;
};

const FixtureCase kCases[] = {
    // The first depth that the shared Engine could not schedule before (its
    // loop-control wiring stopped at three nested levels): four-loop eager and
    // streamed runs must both succeed now.
    {"deep4_flat", true, false, {2, 2, 2, 2}, 4, true},
    {"deep4_carried", false, false, {2, 2, 2, 2}, 4, true},
    // Deeper-than-four control: all loops independent (hop 0).
    {"deep5_flat", true, false, {2, 2, 2, 2, 2}, 5, true},
    {"deep5_flat_multi", true, true, {2, 2, 2, 2, 2}, 5, true},
    {"deep8_flat_multi", true, true, {2, 2, 2, 2, 2, 2, 2, 2}, 8, true},
    // Carried chain through every level (hop 1 at every level).
    {"deep5_carried", false, false, {2, 2, 2, 2, 2}, 5, true},
    {"deep6_carried_uneven", false, false, {7, 2, 2, 2, 2, 2}, 6, false},
    // Every level non-exact (7 groups > 6 enumerated classes): exercises the
    // representative interior/exit layers and the last-iteration mapping.
    {"deep5_carried_last", false, false, {7, 7, 7, 7, 7}, 5, false},
    // Middle loop with zero trips: the subtree emits nothing but the plan still
    // represents its static shape and the carried exits rebind.
    {"deep5_zero_mid", false, false, {2, 3, 0, 1, 2}, 5, true},
    // One-trip loops on the way down plus repeated inner levels.
    {"deep5_one_trip", false, false, {1, 1, 3, 1, 2}, 5, true},
    // Far beyond any "bump the constant" fix: sixteen carried levels, each with a
    // single iteration. The representation has to scale with the structural depth.
    {"deep16_carried", false, false, std::vector<int64_t>(16, 1), 16, true},
};

vfsim::CanonicalVfInfo buildFixture(const FixtureCase &test) {
  if (test.flat)
    return vfsim::deep_test::flatDeep(test.name, test.counts, test.extraAdd);
  return vfsim::deep_test::carriedDeep(test.name, test.counts);
}

// Mirrors Plan::digestLife's mixing (FNV-1a over the lifetime bytes in emission
// order) over the eager materialised stream, so an exact-representative plan can
// be compared bit for bit without parsing any trace file.
uint64_t eagerDigest(const vfsim::PreparedProgram &program) {
  uint64_t hash = 1469598103934665603ull;
  auto mix = [&hash](int64_t value) {
    for (int i = 0; i < 8; ++i) {
      hash ^= static_cast<unsigned char>(
          (static_cast<uint64_t>(value) >> (i * 8)) & 0xff);
      hash *= 1099511628211ull;
    }
  };
  for (const auto &instruction : program.instructions) {
    for (size_t index = 0; index < instruction.srcValueRelease.size(); ++index)
      mix(instruction.srcValueRelease[index] ? 1 : 0);
    for (size_t index = 0; index < instruction.dstValueKeep.size(); ++index)
      mix(instruction.dstValueKeep[index] ? 1 : 0);
  }
  return hash;
}

struct Counts {
  int64_t cycles = 0, vfEnd = 0, linear = 0, events = -1;
  std::string mode;
};

// Keeps the process-wide route switch scoped to one call, so a failing case can
// never leak "stream enabled" into the next one.
struct RouteScope {
  explicit RouteScope(bool stream) { vfsim::setScoringStreamEnabled(stream); }
  ~RouteScope() { vfsim::setScoringStreamEnabled(false); }
};

Counts runRoute(const vfsim::CanonicalVfInfo &vf, bool stream) {
  RouteScope scope(stream);
  const vfsim::CoreVfCostModel model({}, {}, false, false);
  const auto result = model.runVfInfo(vf, 0);
  Counts counts;
  counts.cycles = result.cyclesExecuted;
  counts.vfEnd = result.vfEndCycle;
  counts.linear = result.linearInstCount;
  counts.events = result.scoringEventCount;
  counts.mode = result.scoringMode;
  return counts;
}

// The plan's structural (depth-allocated) representation, checked against the
// eager stream for exact shapes.
void checkPlanShape(const std::string &name, const vfsim::CanonicalVfInfo &vf,
                    const vfsim::PreparedProgram &program, size_t depth,
                    bool exact) {
  vfsim::CompilerOptimizationStats stats;
  const auto hoisted = vfsim::hoistLoopInvariantContext(vf, stats);
  const std::vector<vfsim::CanonicalNode> &context =
      hoisted ? *hoisted : vf.context;
  std::string why;
  const auto plan = vfsim::cursor_lifetime::buildPlanForContext(vf, context, why);
  require(plan.has_value(), name + ": lifetime plan declined: " + why);
  require(plan->maxLoopDepth() == depth,
          name + ": maxLoopDepth " + std::to_string(plan->maxLoopDepth()) +
              " != " + std::to_string(depth));
  require(plan->exactRepresentatives() == exact,
          name + ": representative exactness mismatch");
  require(plan->loops().size() == depth, name + ": loop count mismatch");
  // Flat loop-path views: every instruction path is as deep as the structure and
  // every published loop index is a real loop of the plan.
  for (const auto &info : plan->instructions()) {
    require(info.loopPathSize() <= depth,
            name + ": instruction path deeper than shape");
    const int32_t *loopPath = plan->loopPathData(info);
    for (size_t index = 0; index < info.loopPathSize(); ++index) {
      require(loopPath[index] >= 0 &&
                  static_cast<size_t>(loopPath[index]) < plan->loops().size(),
              name + ": loop path index out of range");
    }
  }
  if (!exact)
    return;
  require(plan->abstractEventCount() == program.instructions.size(),
          name + ": abstract event count " +
              std::to_string(plan->abstractEventCount()) + " != eager " +
              std::to_string(program.instructions.size()));
  require(plan->digestLife() == eagerDigest(program),
          name + ": abstract lifetime digest differs from the eager stream");
}

// Runs the cursor of the real streamed preparation and compares every dynamic
// instruction's lifetime bits with the eager materialised stream. This is the
// discriminating evidence: equal cycles alone could hide a route fallback or a
// compensated "no release" bit.
void checkStreamLifetimeBits(const std::string &name,
                             const vfsim::PreparedProgram &eager,
                             const vfsim::CanonicalVfInfo &vf,
                             const vfsim::ParamDB &db,
                             const vfsim::UarchConfig &cfg) {
  auto plan = vfsim::prepareScoringStream(vf, db, cfg);
  const std::string decline = plan.declineReason == nullptr ? "" : plan.declineReason;
  require(decline.empty(), name + ": streamed preparation declined: " + decline);
  require(plan.cursor != nullptr, name + ": no cursor");
  require(plan.program.instructions.empty(),
          name + ": streamed layout materialised instructions");
  require(plan.eventCount == static_cast<int64_t>(eager.instructions.size()),
          name + ": static event total " +
              std::to_string(plan.eventCount) + " != eager " +
              std::to_string(eager.instructions.size()));
  vfsim::DynamicInst event;
  size_t index = 0;
  while (plan.cursor->next(event)) {
    require(index < eager.instructions.size(),
            name + ": stream longer than eager");
    const vfsim::DynamicInst &reference = eager.instructions[index];
    const std::string where = name + ": event " + std::to_string(index);
    require(event.pc == reference.pc, where + " pc " +
                                          std::to_string(event.pc) + " != " +
                                          std::to_string(reference.pc));
    require(event.iterStack == reference.iterStack,
            where + ": iteration stack differs");
    require(event.srcReleaseViewCount == reference.srcValueRelease.size(),
            where + ": source operand count differs");
    for (size_t operand = 0; operand < reference.srcValueRelease.size();
         ++operand) {
      const bool streamed = event.srcReleaseView != nullptr &&
                            event.srcReleaseView[operand] != 0;
      require(streamed == reference.srcValueRelease[operand],
              where + ": srcValueRelease[" + std::to_string(operand) + "]");
    }
    require(event.dstKeepViewCount == reference.dstValueKeep.size(),
            where + ": destination operand count differs");
    for (size_t operand = 0; operand < reference.dstValueKeep.size();
         ++operand) {
      const bool streamed =
          event.dstKeepView != nullptr && event.dstKeepView[operand] != 0;
      require(streamed == reference.dstValueKeep[operand],
              where + ": dstValueKeep[" + std::to_string(operand) + "]");
    }
    ++index;
  }
  require(index == eager.instructions.size(),
          name + ": stream ended after " + std::to_string(index) + " of " +
              std::to_string(eager.instructions.size()) + " events");
  const std::string tail =
      plan.cursor->declineReason() == nullptr ? "" : plan.cursor->declineReason();
  require(tail.empty(), name + ": cursor declined mid-stream: " + tail);
}

void checkCase(const FixtureCase &test) {
  const auto vf = vfsim::InputAPI::fromCanonical(buildFixture(test));
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  const auto eager = vfsim::prepareProgram(vf, db, cfg, false);
  require(!eager.instructions.empty(),
          std::string(test.name) + ": eager preparation is empty");

  checkPlanShape(test.name, vf, eager, test.depth, test.exact);
  checkStreamLifetimeBits(test.name, eager, vf, db, cfg);

  const Counts eagerRoute = runRoute(vf, false);
  require(eagerRoute.mode == "eager",
          std::string(test.name) + ": default route must stay eager, got " +
              eagerRoute.mode);
  const Counts streamRoute = runRoute(vf, true);
  require(streamRoute.mode == "scoring",
          std::string(test.name) +
              ": deep program must take the streamed route, got " +
              streamRoute.mode);
  require(streamRoute.events == static_cast<int64_t>(eager.instructions.size()),
          std::string(test.name) + ": streamed event count " +
              std::to_string(streamRoute.events) + " != " +
              std::to_string(eager.instructions.size()));
  require(streamRoute.cycles == eagerRoute.cycles,
          std::string(test.name) + ": cyclesExecuted differs");
  require(streamRoute.vfEnd == eagerRoute.vfEnd,
          std::string(test.name) + ": vfEndCycle differs");
  require(streamRoute.linear == eagerRoute.linear,
          std::string(test.name) + ": linearInstCount differs");
  std::cout << "case=" << test.name << " depth=" << test.depth
            << " exact=" << (test.exact ? 1 : 0)
            << " events=" << streamRoute.events
            << " cycles=" << streamRoute.cycles
            << " vfEnd=" << streamRoute.vfEnd
            << " linear=" << streamRoute.linear << '\n';
}

// The representative cross product is the one remaining memory boundary: seven
// non-exact carried levels need 6^7 abstract events, above the plan's 200000
// cap. The streamed plan must decline with the precise reason (the caller then
// degrades to the eager preparation); it must never run a truncated abstract
// stream and silently change the lifetime bits.
void checkAbstractEventCap() {
  const auto vf = vfsim::InputAPI::fromCanonical(
      vfsim::deep_test::carriedDeep("reject_deep7_carried_seven",
                                    std::vector<int64_t>(7, 7)));
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  // 6^7 representative events are above the plan's 200000 abstract-event cap, so
  // the streamed preparation declines with its precise reason instead of running
  // a truncated abstract stream with different lifetime bits.
  const auto plan = vfsim::prepareScoringStream(vf, db, cfg);
  const std::string why = plan.declineReason == nullptr ? "" : plan.declineReason;
  require(!why.empty(), "the cap fixture must not stream");
  require(why.find("abstract-event-cap") != std::string::npos,
          "unexpected cap decline: " + why);

  // The same shape is also above the default canonical dynamic instruction
  // budget (960799 events), and that is what the eager fallback reports: the
  // caller gets two precise refusals instead of a silent bit change.
  bool budgetRejected = false;
  try {
    (void)vfsim::prepareProgram(vf, db, cfg, false);
  } catch (const std::exception &error) {
    budgetRejected =
        std::string(error.what()).find("dynamic instruction limit") !=
        std::string::npos;
  }
  require(budgetRejected,
          "the eager fallback of the cap fixture must hit the dynamic budget");
  std::cout << "abstract_event_cap_decline=" << why << '\n';
  std::cout << "dynamic_budget_decline=eager-dynamic-instruction-limit-exceeded\n";
}
} // namespace

int main() {
  for (const auto &test : kCases)
    checkCase(test);
  checkAbstractEventCap();
  std::cout << "deep_loop_stream=OK\n";
  return 0;
}
