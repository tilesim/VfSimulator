// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
//
// Regression coverage for the opt-in streamed scoring route through the real
// scoring entry (CoreVfCostModel::runVfInfo).
//
// The route is only reachable through the feature switch, so every other test
// exercises the eager preparation exclusively. This one asserts that
//   * the default stays eager and reports no stream counters,
//   * VFSIM-style opt-in really selects the streamed preparation (scoringMode),
//   * the streamed route keeps the eager result: same cycles, vfEndCycle and
//     linearInstCount, with the exact static event count,
//   * a configuration whose in-flight window has no fixed cap -- both
//     theoretical limit modes, and a window whose slot bound does not fit int32
//     -- streams through the grow-on-demand pool instead of being refused, and
//     keeps the eager schedule exactly,
//   * a bounded configuration keeps its fixed slot bound and proves slot reuse
//     (the pool stays far below the stream length),
//   * the stream provider does not outlive the single run it was installed for,
//   * the original configuration validation still rejects invalid fields.
#include "native/api/common/schema.h"
#include "native/api/input_api.h"
#include "native/core/execution/engine.h"
#include "native/core/execution/scoring_stream.h"
#include "native/core/params/database.h"
#include "native/core/params/uarch.h"
#include "native/core/simulator.h"
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Counts {
  int64_t cycles = 0, vfEnd = 0, linear = 0;
  int64_t events = -1;
  std::string mode;
};

std::string describe(const Counts &counts) {
  return std::to_string(counts.cycles) + "/" + std::to_string(counts.vfEnd) +
         "/" + std::to_string(counts.linear) +
         " events=" + std::to_string(counts.events);
}

Counts run(const std::filesystem::path &path, bool stream, bool vloopOnly = false,
           bool directIssue = false) {
  const auto vf = vfsim::InputAPI::loadJson(path);
  vfsim::setScoringStreamEnabled(stream);
  // Empty results directory: the cost-only preparation, i.e. exactly the scoring
  // call the compiler-side integration makes.
  const vfsim::CoreVfCostModel model({}, {}, vloopOnly, directIssue);
  const auto result = model.runVfInfo(vf, 0);
  Counts counts;
  counts.cycles = result.cyclesExecuted;
  counts.vfEnd = result.vfEndCycle;
  counts.linear = result.linearInstCount;
  counts.events = result.scoringEventCount;
  counts.mode = result.scoringMode;
  return counts;
}

// expectedEvents is the static event total of the fixture; it is asserted
// exactly so a silent stream truncation cannot pass as a shorter correct run.
void checkCase(const std::filesystem::path &fixture, const char *name,
               int64_t expectedEvents) {
  require(!vfsim::scoringStreamEnabled(),
          std::string(name) + ": the streamed route must default to off");
  const Counts eager = run(fixture, false);
  require(eager.mode == "eager",
          std::string(name) + ": default route must be eager, got " + eager.mode);
  require(eager.events == -1,
          std::string(name) + ": eager must not report a stream event count");

  const Counts stream = run(fixture, true);
  require(vfsim::scoringStreamEnabled(),
          std::string(name) + ": the switch must enable the streamed route");
  require(stream.mode == "scoring",
          std::string(name) + ": streamed route must be selected, got " +
              stream.mode);
  require(stream.events == expectedEvents,
          std::string(name) + ": event count " +
              std::to_string(stream.events) + " != " +
              std::to_string(expectedEvents));
  require(stream.cycles == eager.cycles,
          std::string(name) + ": cyclesExecuted " +
              std::to_string(stream.cycles) + " != " +
              std::to_string(eager.cycles));
  require(stream.vfEnd == eager.vfEnd,
          std::string(name) + ": vfEndCycle " + std::to_string(stream.vfEnd) +
              " != " + std::to_string(eager.vfEnd));
  require(stream.linear == eager.linear,
          std::string(name) + ": linearInstCount " +
              std::to_string(stream.linear) + " != " +
              std::to_string(eager.linear));

  // Back to the default: the switch must not leak into the next caller.
  vfsim::setScoringStreamEnabled(false);
  const Counts again = run(fixture, false);
  require(again.mode == "eager",
          std::string(name) + ": route must return to eager after reset");

  std::cout << "case=" << name << " eager=" << eager.cycles << "/" << eager.vfEnd
            << "/" << eager.linear << " stream=" << stream.cycles << "/"
            << stream.vfEnd << "/" << stream.linear
            << " events=" << stream.events << '\n';
}

// Both theoretical limit modes lift the IDU window cap (IDU::canAccept accepts
// unconditionally in that mode), so the number of simultaneously borrowed
// instructions is the whole dynamic stream and no fixed slot bound exists. That
// configuration must stream: the Engine grows the slot pool with the real
// in-flight set and reuses released slots instead of reserving an unbounded
// window, and the scored schedule must equal the eager one exactly.
void checkUnboundedConfigsStream(const std::filesystem::path &fixture,
                                 int64_t expectedEvents) {
  struct Mode {
    const char *name;
    bool vloopOnly;
    bool directIssue;
  };
  const Mode modes[] = {
      {"theoretical-limit-vloop-only", true, false},
      {"theoretical-limit-vloop-only-legacy-forwarding-direct-issue", false,
       true}};
  for (const auto &mode : modes) {
    const std::string name = mode.name;
    // Same configuration on both routes: only the preparation differs.
    const Counts eager = run(fixture, false, mode.vloopOnly, mode.directIssue);
    require(eager.mode == "eager",
            name + ": eager control must stay eager, got " + eager.mode);
    const Counts stream = run(fixture, true, mode.vloopOnly, mode.directIssue);
    require(stream.mode == "scoring",
            name + ": an uncapped window must stream, got " + stream.mode);
    require(stream.events == expectedEvents,
            name + ": event count " + std::to_string(stream.events) + " != " +
                std::to_string(expectedEvents));
    require(stream.cycles == eager.cycles,
            name + ": cyclesExecuted " + std::to_string(stream.cycles) +
                " != " + std::to_string(eager.cycles));
    require(stream.vfEnd == eager.vfEnd,
            name + ": vfEndCycle " + std::to_string(stream.vfEnd) + " != " +
                std::to_string(eager.vfEnd));
    require(stream.linear == eager.linear,
            name + ": linearInstCount " + std::to_string(stream.linear) +
                " != " + std::to_string(eager.linear));
    vfsim::setScoringStreamEnabled(false);
    std::cout << "unbounded_mode=" << name << " eager=" << describe(eager)
              << " stream=" << describe(stream) << '\n';
  }
}

// A legal configuration whose queue arithmetic does not fit an int32 slot bound
// must stream as well: 0 means "no fixed cap", not "unsupported". The pool then
// follows the actual in-flight set, which for an effectively uncapped window is
// the whole stream, and the run matches the eager schedule exactly.
void checkUnrepresentableBoundStreams(const std::filesystem::path &fixture,
                                      int64_t expectedEvents) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  require(!cfg.theoreticalLimitMode,
          "the default configuration must not be in theoretical limit mode");
  cfg.iduWindowWidth = std::numeric_limits<int32_t>::max();
  require(vfsim::scoringStreamSlotBound(cfg) == 0,
          "a window whose bound overflows int32 must report 0 (no fixed cap) "
          "instead of wrapping");
  auto plan = vfsim::prepareScoringStream(vf, db, cfg);
  require(plan.cursor != nullptr,
          "an unrepresentable slot bound must not decline the streamed path");
  require(plan.declineReason != nullptr && *plan.declineReason == '\0',
          std::string("unexpected decline: ") + plan.declineReason);
  require(plan.slotBound == 0,
          "an unrepresentable bound must stay 0, the pool grows on demand");
  vfsim::Engine engine(plan.program, cfg, db);
  const auto streamed = vfsim::runScoringStream(plan, engine, 0);
  require(plan.fetched == expectedEvents,
          "stream endpoint " + std::to_string(plan.fetched) + " != " +
              std::to_string(expectedEvents));
  require(engine.streamIssuedInstructions() == expectedEvents,
          "issued " + std::to_string(engine.streamIssuedInstructions()) +
              " != " + std::to_string(expectedEvents));
  // The uncapped window keeps every event in flight at once: the pool grew to
  // exactly the borrowed set and never to the unrepresentable bound.
  require(engine.streamSlotHighWater() == expectedEvents,
          "slot high water " + std::to_string(engine.streamSlotHighWater()) +
              " != " + std::to_string(expectedEvents));

  const auto program = vfsim::prepareProgram(vf, db, cfg, false);
  vfsim::Engine eagerEngine(program, cfg, db);
  const auto eager = eagerEngine.run({}, 0);
  require(streamed.cyclesExecuted == eager.cyclesExecuted,
          "cyclesExecuted " + std::to_string(streamed.cyclesExecuted) +
              " != " + std::to_string(eager.cyclesExecuted));
  require(streamed.vfEndCycle == eager.vfEndCycle,
          "vfEndCycle " + std::to_string(streamed.vfEndCycle) + " != " +
              std::to_string(eager.vfEndCycle));
  require(streamed.linearInstCount == eager.linearInstCount,
          "linearInstCount " + std::to_string(streamed.linearInstCount) +
              " != " + std::to_string(eager.linearInstCount));
  std::cout << "unrepresentable_bound=OK stream=" << streamed.cyclesExecuted
            << "/" << streamed.vfEndCycle << "/" << streamed.linearInstCount
            << " eager=" << eager.cyclesExecuted << "/" << eager.vfEndCycle
            << "/" << eager.linearInstCount
            << " slots=" << engine.streamSlotHighWater() << '\n';
}

// A bounded configuration keeps its derived slot bound and the Engine's safety
// check, and the pool proves reuse: it never grows to the stream length, only to
// the instructions actually in flight.
void checkBoundedSlotReuse(const std::filesystem::path &fixture,
                           int64_t expectedEvents) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  require(!cfg.theoreticalLimitMode,
          "the default configuration must not be in theoretical limit mode");
  const int32_t bound = vfsim::scoringStreamSlotBound(cfg);
  require(bound > 0, "a bounded configuration must derive a positive bound");
  auto plan = vfsim::prepareScoringStream(vf, db, cfg);
  require(plan.slotBound == bound,
          "the plan must carry the derived bound " + std::to_string(bound));
  vfsim::Engine engine(plan.program, cfg, db);
  const auto streamed = vfsim::runScoringStream(plan, engine, 0);
  require(streamed.cyclesExecuted > 0, "the bounded stream must execute");
  require(plan.fetched == expectedEvents,
          "stream endpoint " + std::to_string(plan.fetched) + " != " +
              std::to_string(expectedEvents));
  require(engine.streamSlotHighWater() > 0, "slots must have been borrowed");
  require(engine.streamSlotHighWater() <= plan.slotBound,
          "slot high water " + std::to_string(engine.streamSlotHighWater()) +
              " exceeded the derived bound " + std::to_string(plan.slotBound));
  require(engine.streamSlotHighWater() < expectedEvents,
          "the bounded pool must reuse released slots instead of holding the "
          "whole stream (" +
              std::to_string(engine.streamSlotHighWater()) + " vs " +
              std::to_string(expectedEvents) + ")");
  std::cout << "bounded_reuse=OK slots=" << engine.streamSlotHighWater()
            << " bound=" << plan.slotBound << " events=" << expectedEvents
            << '\n';
}

// An uncapped window pulls the whole stream in the first control step, so the
// pool must grow to exactly that many borrowed slots and still report a budget
// failure instead of a short success when the cycle budget runs out.
void checkUnboundedSlotGrowthAndBudget(const std::filesystem::path &fixture,
                                     int64_t expectedEvents) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, true, false);
  require(cfg.theoreticalLimitMode,
          "vloop-only must enable the theoretical limit mode");
  require(vfsim::scoringStreamSlotBound(cfg) == 0,
          "an uncapped window has no fixed slot bound");
  auto plan = vfsim::prepareScoringStream(vf, db, cfg);
  require(plan.slotBound == 0 &&
              (plan.declineReason == nullptr || *plan.declineReason == '\0'),
          "an uncapped window must stream with an on-demand pool");
  vfsim::Engine engine(plan.program, cfg, db);
  const auto streamed = vfsim::runScoringStream(plan, engine, 0);
  require(streamed.cyclesExecuted > 0, "the uncapped stream must execute");
  require(plan.fetched == expectedEvents,
          "stream endpoint " + std::to_string(plan.fetched) + " != " +
              std::to_string(expectedEvents));
  require(engine.streamIssuedInstructions() == expectedEvents,
          "issued " + std::to_string(engine.streamIssuedInstructions()) +
              " != " + std::to_string(expectedEvents));
  require(engine.streamSlotHighWater() == expectedEvents,
          "slot high water " + std::to_string(engine.streamSlotHighWater()) +
              " != " + std::to_string(expectedEvents));

  // Budget refusal on the uncapped pool: the same runtime error as eager, never
  // a quietly truncated stream.
  auto budgetPlan = vfsim::prepareScoringStream(vf, db, cfg);
  vfsim::Engine budgetEngine(budgetPlan.program, cfg, db);
  std::string error;
  try {
    (void)vfsim::runScoringStream(budgetPlan, budgetEngine, 1);
  } catch (const std::exception &e) {
    error = e.what();
  }
  require(error == "Simulation did not complete before max_cycles: cycle=1",
          std::string("unexpected budget error: ") + error);
  std::cout << "unbounded_growth=OK slots=" << engine.streamSlotHighWater()
            << " budget=OK\n";
}

// A streamed Engine is single-run by construction: when the run ends (normally
// or with a budget refusal) the provider is detached and the engine keeps
// partially borrowed instructions, so a second run must fail with a clear logic
// error before it touches any queue. It used to call into the destroyed provider
// and segfault.
void checkSingleRunContract(const std::filesystem::path &fixture) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  {
    auto plan = vfsim::prepareScoringStream(vf, db, cfg);
    require(plan.declineReason == nullptr || *plan.declineReason == '\0',
            "the fixture must be streamable");
    vfsim::Engine engine(plan.program, cfg, db);
    const auto first = vfsim::runScoringStream(plan, engine, 0);
    require(first.cyclesExecuted > 0,
            "the streamed run must execute the program");
    bool rejected = false;
    try {
      (void)engine.run({}, 0);
    } catch (const std::logic_error &e) {
      rejected =
          std::string(e.what()).find("exactly one run") != std::string::npos;
    }
    require(rejected,
            "a second run on a streamed Engine must be refused with a logic "
            "error naming the single-run contract");
  }
  {
    auto plan = vfsim::prepareScoringStream(vf, db, cfg);
    vfsim::Engine engine(plan.program, cfg, db);
    std::string budgetError;
    try {
      (void)vfsim::runScoringStream(plan, engine, 5);
    } catch (const std::exception &e) {
      budgetError = e.what();
    }
    require(budgetError ==
                "Simulation did not complete before max_cycles: cycle=5",
            std::string("unexpected budget error: ") + budgetError);
    bool rejected = false;
    try {
      (void)engine.run({}, 0);
    } catch (const std::logic_error &e) {
      rejected =
          std::string(e.what()).find("exactly one run") != std::string::npos;
    }
    require(rejected,
            "a budget-refused streamed run must consume the Engine as well");
  }
  std::cout << "single_run=OK\n";
}

// The provider takes over instruction supply, so a program that already
// materialised its instructions would have them silently dropped.
void checkMaterializedProgramRejected(const std::filesystem::path &fixture) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  const auto program = vfsim::prepareProgram(vf, db, cfg, false);
  require(!program.instructions.empty(),
          "the eager preparation must materialise instructions");
  vfsim::Engine engine(program, cfg, db);
  bool rejected = false;
  try {
    engine.useInstructionStream([] { return true; },
                                [](vfsim::DynamicInst &) {});
  } catch (const std::logic_error &) {
    rejected = true;
  }
  require(rejected,
          "useInstructionStream must refuse a materialised program instead of "
          "dropping its instructions");
  std::cout << "materialized_program=OK\n";
}

// A plan with no cursor must be refused by the runner instead of running an
// empty (or truncated) stream; a recorded decline reason is reported verbatim.
void checkDeclinedPlanRejected(const std::filesystem::path &fixture) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
  {
    vfsim::ScoringStream plan;
    vfsim::Engine engine(plan.program, cfg, db);
    std::string error;
    try {
      (void)vfsim::runScoringStream(plan, engine, 0);
    } catch (const std::logic_error &e) {
      error = e.what();
    }
    require(error == "runScoringStream requires a streamable plan: no cursor "
                     "was prepared",
            std::string("unexpected refusal: ") + error);
  }
  {
    vfsim::ScoringStream plan;
    plan.declineReason = "synthetic-decline";
    vfsim::Engine engine(plan.program, cfg, db);
    std::string error;
    try {
      (void)vfsim::runScoringStream(plan, engine, 0);
    } catch (const std::logic_error &e) {
      error = e.what();
    }
    require(error.find("synthetic-decline") != std::string::npos,
            std::string("the decline reason must be reported: ") + error);
  }
  std::cout << "declined_plan=OK\n";
}

// Resource configuration is still validated by the original path before a plan
// exists: streaming never swallows an invalid field and never runs an
// unresolved configuration.
void checkInvalidConfigStillRejected(const std::filesystem::path &fixture) {
  const auto vf = vfsim::InputAPI::loadJson(fixture);
  vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
  auto overrides = vf.uarch;
  overrides["physical_predicate_registers"] = int64_t{0};
  std::string error;
  try {
    (void)vfsim::resolveUarch(db.uarch(), overrides, true, false);
  } catch (const std::exception &e) {
    error = e.what();
  }
  require(error.find("physical_predicate_registers") != std::string::npos,
          std::string("an invalid resource field must still be rejected: ") +
              error);
  std::cout << "invalid_config=OK\n";
}
} // namespace

int main() {
  const auto root = std::filesystem::path(VFSIM_SOURCE_ROOT) / "VFtest/canonical";
  checkCase(root / "fixtures/v1_valid_loop.json", "v1_valid_loop", 4);
  checkCase(root / "fixtures/v1_valid_loop_carried.json", "v1_valid_loop_carried",
            4);
  checkCase(root / "VADD_twoloop.json", "VADD_twoloop", 96);
  checkUnboundedConfigsStream(root / "fixtures/v1_valid_loop.json", 4);
  checkUnrepresentableBoundStreams(root / "fixtures/v1_valid_loop.json", 4);
  checkBoundedSlotReuse(root / "VADD_twoloop.json", 96);
  checkUnboundedSlotGrowthAndBudget(root / "fixtures/v1_valid_loop.json", 4);
  checkSingleRunContract(root / "fixtures/v1_valid_loop.json");
  checkMaterializedProgramRejected(root / "fixtures/v1_valid_loop.json");
  checkDeclinedPlanRejected(root / "fixtures/v1_valid_loop.json");
  checkInvalidConfigStillRejected(root / "fixtures/v1_valid_loop.json");
  std::cout << "scoring_stream=OK\n";
  return 0;
}
