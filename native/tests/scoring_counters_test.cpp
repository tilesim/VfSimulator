// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
//
// Regression coverage for the compiler-selection counters the streamed scoring
// plan reports.
//
// The compiler path no longer walks a materialised instruction vector, so the
// five counters (predicate sets, vector dups, loop vector dups, horizontal
// reductions, loop loads) must come from the very same post-LICM graph the
// streamed plan is built from. This test asserts
//   * the streamed counters equal the eager oracle on real fixtures and are not
//     trivially zero,
//   * the walk is trip-weighted, loop-depth aware and skips empty loops,
//   * an unresolvable trip count or an overflowing product zeroes the counters
//     and reports ok=false instead of guessing,
//   * a plan that declines never reports counters, so the caller must fail the
//     scoring step instead of publishing zeros.
#include "native/api/input_api.h"
#include "native/core/execution/engine.h"
#include "native/core/execution/instruction_counters.h"
#include "native/core/execution/prepare.h"
#include "native/core/execution/scoring_stream.h"
#include "native/core/params/database.h"
#include "native/core/params/uarch.h"
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool same(const vfsim::InstructionCounters &lhs,
          const vfsim::InstructionCounters &rhs) {
  return lhs.horizontalReductions == rhs.horizontalReductions &&
         lhs.loopLoads == rhs.loopLoads &&
         lhs.predicateSets == rhs.predicateSets &&
         lhs.vectorDups == rhs.vectorDups &&
         lhs.loopVectorDups == rhs.loopVectorDups;
}

int64_t total(const vfsim::InstructionCounters &counters) {
  return counters.horizontalReductions + counters.loopLoads +
         counters.predicateSets + counters.vectorDups + counters.loopVectorDups;
}

std::string describe(const vfsim::InstructionCounters &counters) {
  return "hr=" + std::to_string(counters.horizontalReductions) +
         " ll=" + std::to_string(counters.loopLoads) +
         " ps=" + std::to_string(counters.predicateSets) +
         " vd=" + std::to_string(counters.vectorDups) +
         " lvd=" + std::to_string(counters.loopVectorDups);
}

vfsim::CanonicalNode instructionNode(const std::string &opcode, int64_t id) {
  vfsim::CanonicalInstruction instruction;
  instruction.instructionId = "i" + std::to_string(id);
  instruction.opcode = opcode;
  return vfsim::CanonicalNode::makeInstruction(std::move(instruction));
}

vfsim::CanonicalNode loopNode(vfsim::CanonicalIntegerExpression count,
                              std::vector<vfsim::CanonicalNode> body,
                              int64_t id) {
  vfsim::CanonicalLoop loop;
  loop.loopId = "l" + std::to_string(id);
  loop.count = std::move(count);
  loop.body = std::move(body);
  return vfsim::CanonicalNode::makeLoop(std::move(loop));
}

// One fixture: the streamed plan must report exactly what the eager engine's
// own predicate over its materialised instruction vector reports, and both
// routes must agree on the cycle count.
void checkFixture(const std::filesystem::path &fixture, const char *name,
                  bool expectNonZero) {
  using namespace vfsim;
  auto vf = InputAPI::fromCanonical(InputAPI::loadJson(fixture));
  ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = resolveUarch(db.uarch(), vf.uarch, false, false);

  // Eager oracle: the compact (no-trace) preparation the scoring route used
  // before it became streamed, plus the same predicate over its instructions.
  const auto eager = prepareProgram(vf, db, cfg, false);
  const auto oracle = countMaterialisedInstructionCounters(eager);
  Engine eagerEngine(eager, cfg, db);
  const auto eagerResult = eagerEngine.run({}, 0);

  InstructionCounters counters;
  bool ok = false;
  auto plan = prepareScoringStreamWithCounters(vf, db, cfg, &counters, &ok);
  require(plan.declineReason == nullptr || *plan.declineReason == '\0',
          std::string(name) + ": unexpected decline: " + plan.declineReason);
  require(ok, std::string(name) + ": counters must resolve");
  require(plan.eventCount >= 0, std::string(name) + ": no static event total");
  // The streamed plan must not fall back to materialising the eager program:
  // an empty instruction vector is what makes the Engine refuse a second route.
  require(plan.program.instructions.empty(),
          std::string(name) + ": the streamed plan must stay streamed");

  Engine engine(plan.program, cfg, db);
  const auto streamed = runScoringStream(plan, engine, 0);
  require(plan.fetched == plan.eventCount,
          std::string(name) + ": streamed " + std::to_string(plan.fetched) +
              " of " + std::to_string(plan.eventCount) + " events");
  require(streamed.vfEndCycle == eagerResult.vfEndCycle,
          std::string(name) + ": vfEndCycle " +
              std::to_string(streamed.vfEndCycle) + " != " +
              std::to_string(eagerResult.vfEndCycle));
  require(same(counters, oracle),
          std::string(name) + ": streamed counters " + describe(counters) +
              " != eager oracle " + describe(oracle));
  if (expectNonZero)
    require(total(counters) > 0,
            std::string(name) + ": counters must not be all zero");

  std::cout << "fixture=" << name << " events=" << plan.eventCount
            << " vf_end=" << streamed.vfEndCycle << " " << describe(counters)
            << '\n';
}

// The walk itself: trip weighting, depth rules, and empty loops.
void checkFiveFieldWalk() {
  using namespace vfsim;
  CanonicalVfInfo model;
  std::vector<CanonicalNode> inner;
  inner.push_back(instructionNode("VDUP", 1));
  inner.push_back(instructionNode("VLDS", 2));
  inner.push_back(instructionNode("VCADD", 3));
  std::vector<CanonicalNode> outer;
  outer.push_back(instructionNode("PSET_B8", 4));
  outer.push_back(instructionNode("VLDS", 5));
  outer.push_back(instructionNode("VDUP", 6));
  outer.push_back(instructionNode("VCADD", 7));
  outer.push_back(loopNode(int64_t{3}, std::move(inner), 1));
  std::vector<CanonicalNode> context;
  // Outside every loop only the unconditional predicates count.
  context.push_back(instructionNode("VLDS", 8));
  context.push_back(instructionNode("VCADD", 9));
  context.push_back(loopNode(int64_t{4}, std::move(outer), 2));
  // A zero-trip loop emits nothing at all.
  std::vector<CanonicalNode> emptyTrip;
  emptyTrip.push_back(instructionNode("VDUP", 10));
  context.push_back(loopNode(int64_t{0}, std::move(emptyTrip), 3));
  model.context = std::move(context);

  bool ok = false;
  const auto counters = countInstructionCounters(model, model.context, &ok);
  require(ok, "the nested walk must resolve");
  // VCADD: 1 outside + 4 (outer body) + 4*3 (inner body) = 17.
  require(counters.horizontalReductions == 17,
          "horizontalReductions " +
              std::to_string(counters.horizontalReductions) + " != 17");
  // VLDS: the top-level one is outside a loop; 4 + 4*3 inside = 16.
  require(counters.loopLoads == 16,
          "loopLoads " + std::to_string(counters.loopLoads) + " != 16");
  require(counters.predicateSets == 4,
          "predicateSets " + std::to_string(counters.predicateSets) + " != 4");
  require(counters.vectorDups == 16,
          "vectorDups " + std::to_string(counters.vectorDups) + " != 16");
  require(counters.loopVectorDups == 16,
          "loopVectorDups " + std::to_string(counters.loopVectorDups) +
              " != 16");
  std::cout << "five_field_walk=OK " << describe(counters) << '\n';
}


// A block-repeat template is one row template repeated N times, not a dynamic
// logical loop: its preheader PLDS/VDUP must not be trip-counted as loop ops,
// while the inner row loop still is. This mirrors the eager expander skipping
// the repeat wrapper frame.
void checkBlockRepeatDepth() {
  using namespace vfsim;
  CanonicalVfInfo model;
  std::vector<CanonicalNode> inner;
  inner.push_back(instructionNode("VDUP", 1));
  inner.push_back(instructionNode("VLDS", 2));
  inner.push_back(instructionNode("VCADD", 3));
  std::vector<CanonicalNode> row;
  row.push_back(instructionNode("PLDS", 4));
  row.push_back(instructionNode("VDUP", 5));
  row.push_back(loopNode(int64_t{3}, std::move(inner), 1));
  CanonicalLoop repeat;
  repeat.loopId = "rows";
  repeat.count = int64_t{4};
  repeat.body = std::move(row);
  repeat.blockRepeat = true;
  model.context.push_back(CanonicalNode::makeLoop(std::move(repeat)));

  bool ok = false;
  const auto counters = countInstructionCounters(model, model.context, &ok);
  require(ok, "block-repeat counters must resolve");
  // 4 rows * 3 inner trips.
  require(counters.horizontalReductions == 12,
          "repeat horizontalReductions " +
              std::to_string(counters.horizontalReductions));
  // Only the inner VLDS is a loop load; the row preheader PLDS is not.
  require(counters.loopLoads == 12,
          "repeat loopLoads " + std::to_string(counters.loopLoads));
  // VDUP: 4 preheader dups + 4*3 inner dups.
  require(counters.vectorDups == 16,
          "repeat vectorDups " + std::to_string(counters.vectorDups));
  require(counters.loopVectorDups == 12,
          "repeat loopVectorDups " + std::to_string(counters.loopVectorDups));
  std::cout << "block_repeat_depth=OK " << describe(counters) << '\n';
}

// An unresolvable trip count must refuse the counters, not count a guess.
void checkUnresolvedTripCount() {
  using namespace vfsim;
  CanonicalVfInfo model;
  std::vector<CanonicalNode> body;
  body.push_back(instructionNode("VCADD", 1));
  model.context.push_back(
      loopNode(std::string("MISSING_PARAM"), std::move(body), 1));
  bool ok = true;
  const auto counters = countInstructionCounters(model, model.context, &ok);
  require(!ok, "an unresolved trip count must report ok=false");
  require(total(counters) == 0, "a refused walk must not publish counters");
  std::cout << "unresolved_trip_count=OK\n";
}

// A product that does not fit int64 must refuse the counters as well.
void checkOverflowingProduct() {
  using namespace vfsim;
  CanonicalVfInfo model;
  std::vector<CanonicalNode> body;
  body.push_back(instructionNode("VCADD", 1));
  model.context.push_back(
      loopNode(int64_t{4000000000}, std::move(body), 1));
  std::vector<CanonicalNode> outerBody;
  outerBody.push_back(loopNode(int64_t{4000000000}, model.context, 2));
  model.context = std::move(outerBody);
  bool ok = true;
  const auto counters = countInstructionCounters(model, model.context, &ok);
  require(!ok, "an overflowing trip product must report ok=false");
  require(total(counters) == 0, "an overflowing walk must not publish counters");
  std::cout << "overflowing_product=OK\n";
}

// A shape the cursor cannot cover must leave no cursor, so the compiler-side
// caller fails the group instead of running an empty or partial stream. The
// counters may be computable from the static graph, but they are unusable
// without a run, and ok=false on any counted failure must never publish zeros.
void checkDeclinedModelReportsNoCursor(const std::filesystem::path &fixture) {
  using namespace vfsim;
  auto vf = InputAPI::fromCanonical(InputAPI::loadJson(fixture));
  ParamDB db(VFSIM_SOURCE_ROOT);
  auto cfg = resolveUarch(db.uarch(), vf.uarch, false, false);
  // The fixture emits more events than this budget allows: the cursor rejects
  // the whole program before the first event.
  cfg.canonicalDynamicInstructionLimit = 1;
  InstructionCounters counters;
  bool ok = false;
  const auto plan =
      prepareScoringStreamWithCounters(vf, db, cfg, &counters, &ok);
  // A cursor decline keeps the (unusable) handle and reports the reason;
  // runScoringStream refuses any plan whose declineReason is set.
  require(plan.declineReason != nullptr && *plan.declineReason != '\0',
          "an over-budget model must decline before any event");
  require(std::string(plan.declineReason) == "dynamic-instruction-limit-exceeded",
          std::string("unexpected decline: ") + plan.declineReason);
  if (!ok)
    require(total(counters) == 0,
            "a counter failure must not publish counters");
  std::cout << "declined_model=OK reason=" << plan.declineReason << '\n';
}

// The uncapped configuration (theoretical limit mode) is a scoring
// configuration, not a refusal: it streams through the on-demand pool and must
// still report exact counters alongside the eager cycle count.
void checkUncappedConfigStillCounts(const std::filesystem::path &fixture) {
  using namespace vfsim;
  auto vf = InputAPI::fromCanonical(InputAPI::loadJson(fixture));
  ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = resolveUarch(db.uarch(), vf.uarch, true, false);
  require(cfg.theoreticalLimitMode, "the uncapped configuration is expected");

  const auto eager = prepareProgram(vf, db, cfg, false);
  const auto oracle = countMaterialisedInstructionCounters(eager);
  Engine eagerEngine(eager, cfg, db);
  const auto eagerResult = eagerEngine.run({}, 0);

  InstructionCounters counters;
  bool ok = false;
  auto plan = prepareScoringStreamWithCounters(vf, db, cfg, &counters, &ok);
  require(plan.declineReason == nullptr || *plan.declineReason == '\0',
          std::string("uncapped configuration must stream, declined: ") +
              plan.declineReason);
  require(plan.slotBound == 0, "the uncapped configuration has no fixed bound");
  require(ok, "counters must resolve in the uncapped configuration");
  Engine engine(plan.program, cfg, db);
  const auto streamed = runScoringStream(plan, engine, 0);
  require(streamed.vfEndCycle == eagerResult.vfEndCycle,
          "uncapped stream vfEndCycle " +
              std::to_string(streamed.vfEndCycle) + " != eager " +
              std::to_string(eagerResult.vfEndCycle));
  require(same(counters, oracle), "uncapped counters " + describe(counters) +
                                      " != eager oracle " + describe(oracle));
  require(plan.fetched == plan.eventCount,
          "the uncapped stream must still be exact");
  std::cout << "uncapped_config=OK events=" << plan.fetched << " "
            << describe(counters) << '\n';
}
} // namespace

int main() {
  const auto root = std::filesystem::path(VFSIM_SOURCE_ROOT) / "VFtest/canonical";
  checkFixture(root / "fixtures/v1_valid_loop.json", "v1_valid_loop", true);
  // The carried-loop fixture has no counted opcode; it still has to match the
  // eager oracle exactly, which is the zero-vs-zero half of the contract.
  checkFixture(root / "fixtures/v1_valid_loop_carried.json",
               "v1_valid_loop_carried", false);
  checkFixture(root / "VADD_twoloop.json", "VADD_twoloop", true);
  checkFiveFieldWalk();  checkBlockRepeatDepth();
  checkUnresolvedTripCount();
  checkOverflowingProduct();
  checkDeclinedModelReportsNoCursor(root / "fixtures/v1_valid_loop.json");
  checkUncappedConfigStillCounts(root / "fixtures/v1_valid_loop.json");
  checkUncappedConfigStillCounts(root / "VADD_twoloop.json");
  std::cout << "scoring_counters=OK\n";
  return 0;
}
