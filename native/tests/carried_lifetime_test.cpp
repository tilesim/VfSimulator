// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/api/input_api.h"
#include "native/core/execution/scoring_stream.h"
#include "native/core/params/uarch.h"
#include "native/core/simulator.h"
#include "native/tests/deep_stream_models.h"
#include <iostream>
#include <stdexcept>

namespace {
using namespace vfsim;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

CanonicalVfInfo carriedChain(int stages, int64_t trips, int64_t unroll,
                            int64_t registers) {
  auto vf = deep_test::flatDeep("delayed-carried-aliases", {trips}, true);
  auto loop = *std::get<std::shared_ptr<const CanonicalLoop>>(vf.context[0].payload);
  loop.unroll = unroll;
  auto &add = std::get<CanonicalInstruction>(loop.body[1].payload);
  add.inputs[0].valueId = "entry." + std::to_string(stages - 1);
  add.inputs[1].valueId = "v.load.0";
  // Simultaneous carried updates: state0 = current load, state1 = old state0,
  // state2 = old state1, ... . The load is used now and again 'stages' trips later.
  for (int i = 0; i < stages; ++i) {
    const auto id = std::to_string(i);
    vf.values.emplace("entry." + id, deep_test::value(
        "entry." + id, "state." + id, CanonicalStorageKind::Register, "fp32", {64}));
    vf.values.emplace("exit." + id, deep_test::value(
        "exit." + id, "state." + id, CanonicalStorageKind::Register, "fp32",
        {64}, loop.loopId));
    loop.carriedValues.push_back({"state." + id, "entry." + id,
        i == 0 ? "v.load.0" : "entry." + std::to_string(i - 1), "exit." + id});
  }
  vf.context[0] = CanonicalNode::makeLoop(std::move(loop));
  vf.uarch["vreg_num"] = registers;
  return InputAPI::fromCanonical(vf);
}

void compare(const CanonicalVfInfo &vf, bool shouldStream) {
  ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = resolveUarch(db.uarch(), vf.uarch, false, false);
  auto plan = prepareScoringStream(vf, db, cfg);
  const std::string reason = plan.declineReason == nullptr ? "" : plan.declineReason;
  const bool supported = reason.empty();
  require(supported == shouldStream,
          "unexpected lifetime support: " + reason);

  if (supported) {
    const auto eager = prepareProgram(vf, db, cfg, false);
    DynamicInst event;
    size_t index = 0;
    while (plan.cursor->next(event)) {
      require(index < eager.instructions.size(), "cursor emitted an extra event");
      const auto &expected = eager.instructions[index++];
      for (size_t operand = 0; operand < expected.src.size(); ++operand)
        require(expected.srcReleased(operand) == event.srcReleased(operand),
                "source last-use differs at event " + std::to_string(index - 1));
      for (size_t operand = 0; operand < expected.dst.size(); ++operand)
        require(expected.dstKept(operand) == event.dstKept(operand),
                "destination keep differs at event " + std::to_string(index - 1));
    }
    require(index == eager.instructions.size(), "cursor ended early");
    require(*plan.cursor->declineReason() == '\0', "cursor failed during lowering");
  } else {
    require(reason.find("alias-back-edge") != std::string::npos,
            "unsupported carried transfer must report its reason");
  }

  CoreVfCostModel model(VFSIM_SOURCE_ROOT, {});
  auto score = [&](bool stream) {
    setScoringStreamEnabled(stream);
    try {
      return std::make_pair(model.runVfInfo(vf, 1000), std::string{});
    } catch (const std::runtime_error &error) {
      return std::make_pair(SimulationResult{}, std::string(error.what()));
    }
  };
  const auto previous = score(false), current = score(true);
  setScoringStreamEnabled(false);
  require(previous.second == current.second,
          "streamed entry changed the runtime failure: " + previous.second +
          " vs " + current.second);
  // An unrolled group can require more registers than the configured pool.
  // Preserve that budget failure instead of obtaining a spurious successful score.
  if (!previous.second.empty()) {
    require(previous.second.find("max_cycles") != std::string::npos,
            "unexpected scoring failure: " + previous.second);
    return;
  }
  const auto &eager = previous.first;
  const auto &result = current.first;
  require(eager.vfEndCycle == result.vfEndCycle, "carried chain changed VF cycles");
  require(eager.cyclesExecuted == result.cyclesExecuted, "carried chain changed executed cycles");
  require(eager.linearInstCount == result.linearInstCount, "carried chain changed instruction count");
  require(shouldStream ? result.scoringMode == "scoring"
                       : result.scoringMode.find("eager-fallback:") == 0,
          "public entry selected the wrong preparation route");
  if (!shouldStream)
    require(result.scoringEventCount == -1, "fallback must not publish streamed event counts");
}

void checkSelfCarriedState() {
  auto vf = carriedChain(1, 20, 1, 8);
  auto loop = *std::get<std::shared_ptr<const CanonicalLoop>>(vf.context[0].payload);
  loop.carriedValues[0].backEdgeValueId = "entry.0";
  vf.context[0] = CanonicalNode::makeLoop(std::move(loop));
  compare(InputAPI::fromCanonical(vf), true);
}

void checkNestedCarriedTransfer() {
  auto vf = carriedChain(3, 20, 1, 8);
  auto loop = *std::get<std::shared_ptr<const CanonicalLoop>>(vf.context[0].payload);
  vf.values.emplace("nested.exit", deep_test::value(
      "nested.exit", "nested", CanonicalStorageKind::Register, "fp32",
      {64}, "nested.transfer"));
  CanonicalLoop nested;
  nested.loopId = "nested.transfer";
  nested.induction.variableId = "j";
  nested.count = int64_t{1};
  nested.carriedValues.push_back({"nested", "entry.0", "entry.0", "nested.exit"});
  loop.body.push_back(CanonicalNode::makeLoop(std::move(nested)));
  loop.carriedValues[1].backEdgeValueId = "nested.exit";
  vf.context[0] = CanonicalNode::makeLoop(std::move(loop));
  compare(InputAPI::fromCanonical(vf), false);
}

void checkInvariantCarriedBackEdge() {
  auto vf = carriedChain(1, 20, 1, 8);
  auto loop = *std::get<std::shared_ptr<const CanonicalLoop>>(vf.context[0].payload);
  vf.values.at("r.hs").shape = {64};
  loop.carriedValues[0].backEdgeValueId = "r.hs";
  vf.context[0] = CanonicalNode::makeLoop(std::move(loop));
  compare(InputAPI::fromCanonical(vf), true);
}

void checkNonRegisterCarriedState(CanonicalStorageKind storage) {
  auto vf = carriedChain(1, 20, 1, 8);
  auto loop = *std::get<std::shared_ptr<const CanonicalLoop>>(vf.context[0].payload);
  const auto dtype = storage == CanonicalStorageKind::Scalar ? "uint32" : "fp32";
  const auto object = storage == CanonicalStorageKind::UB
                          ? std::optional<std::string>("ub.mem") : std::nullopt;
  vf.values.emplace("state.entry", deep_test::value(
      "state.entry", "state", storage, dtype, {}, std::nullopt, object));
  vf.values.emplace("state.back", deep_test::value(
      "state.back", "state", storage, dtype, {}, "nested.state", object));
  vf.values.emplace("state.exit", deep_test::value(
      "state.exit", "state", storage, dtype, {}, loop.loopId, object));
  CanonicalLoop nested;
  nested.loopId = "nested.state";
  nested.induction.variableId = "j";
  nested.count = int64_t{1};
  nested.carriedValues.push_back({"state", "state.entry", "state.entry", "state.back"});
  loop.body.push_back(CanonicalNode::makeLoop(std::move(nested)));
  loop.carriedValues.push_back({"state", "state.entry", "state.back", "state.exit"});
  vf.context[0] = CanonicalNode::makeLoop(std::move(loop));
  compare(InputAPI::fromCanonical(vf), true);
}
} // namespace

int main() {
  try {
    // Original regression: eager=142, unsafe streamed=116 with eight registers.
    compare(carriedChain(3, 20, 1, 8), false);
    for (int stages : {1, 2, 3, 5})
      for (int64_t trips : {0, 4, 6, 7, 12, 20, 28})
        for (int64_t unroll : {1, 2, 4})
          if (trips % unroll == 0)
            for (int64_t registers : {8, 16})
              // The existing abstraction enumerates up to six groups exactly.
              compare(carriedChain(stages, trips, unroll, registers),
                      stages == 1 || trips / unroll <= 6);
    checkSelfCarriedState();
    checkNestedCarriedTransfer();
    checkInvariantCarriedBackEdge();
    checkNonRegisterCarriedState(CanonicalStorageKind::Scalar);
    checkNonRegisterCarriedState(CanonicalStorageKind::UB);
    std::cout << "carried lifetime and fallback checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
