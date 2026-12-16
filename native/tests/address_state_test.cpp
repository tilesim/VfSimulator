// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/tests/support.h"
#include "native/core/uarch/idu.h"

#include <iostream>
#include <stdexcept>

using namespace vfsim;

static void require(bool condition) {
  if (!condition)
    throw std::runtime_error("Address state assertion failed");
}

static CanonicalMemoryAccess access(const std::string &state, bool update) {
  CanonicalMemoryAccess memory;
  memory.baseObjectId = "same_allocation";
  memory.accessKind = CanonicalAccessKind::Read;
  memory.addressStateId = state;
  if (update) {
    memory.updateMode = "post_update";
    memory.postUpdateDeltaBytes = CanonicalAffineExpression{256, {}};
  }
  return memory;
}

int main() {
  CanonicalVfInfo vf;
  vf.storageObjects.emplace(
      "same_allocation",
      CanonicalStorageObject{
          "same_allocation", CanonicalStorageKind::UB, {}, std::nullopt});
  CanonicalValue memoryValue;
  memoryValue.definitionId = "mem";
  memoryValue.logicalId = "mem";
  memoryValue.storage = CanonicalStorageKind::UB;
  memoryValue.storageObjectId = "same_allocation";
  memoryValue.dtype = "fp32";
  vf.values.emplace("mem", memoryValue);
  for (int i = 0; i < 3; ++i) {
    const auto id = "load" + std::to_string(i);
    const auto def = "value" + std::to_string(i);
    CanonicalValue value;
    value.definitionId = def;
    value.logicalId = def;
    value.storage = CanonicalStorageKind::Register;
    value.dtype = "fp32";
    value.producerNodeId = id;
    vf.values.emplace(def, value);
    CanonicalInstruction inst;
    inst.instructionId = id;
    inst.opcode = "VLDS";
    inst.form = "fp32";
    inst.instructionClass = CanonicalInstructionClass::Load;
    inst.inputs.push_back(
        {"mem", CanonicalOperandRole::Memory, "fp32", access("p", true)});
    inst.outputs.push_back(
        {def, CanonicalOperandRole::Destination, "fp32", std::nullopt});
    vf.context.push_back(CanonicalNode::makeInstruction(std::move(inst)));
  }
  require(validateCanonicalVfInfo(vf).ok());
  const ParamDB db(VFSIM_SOURCE_ROOT);
  const auto lowered =
      prepareProgram(InputAPI::fromCanonical(vf), db, db.uarch());
  require(lowered.instructions.size() == 3);
  require(lowered.instructions[1].memoryAccesses[0].addressStateId == "p");
  require(runProgram(vf, db).vfEndCycle > 0);
  // Explicit update dependencies take precedence. For implicit addresses,
  // varying the number of uses of the same span, not the loop nesting,
  // determines whether the offset needs to be reconstructed.
  for (int rows : {1, 4}) {
    auto sample = vf;
    CanonicalLoop scan;
    scan.loopId = "scan";
    scan.induction = {"col", int64_t{0}, int64_t{64}};
    scan.count = int64_t{5};
    scan.body = sample.context;
    for (int i = 0; i < 3; ++i) {
      auto &mem = *std::get<CanonicalInstruction>(scan.body[i].payload)
                       .inputs[0].memoryAccess;
      if (i != 2)
        mem = access(i ? "advancing" : "reused", false);
      mem.offset.terms.push_back({"col", 1});
      if (i == 1)
        mem.offset.terms.push_back({"row", 320});
    }
    CanonicalLoop outer;
    outer.loopId = "tiles";
    outer.induction.variableId = "row";
    outer.count = int64_t{rows};
    outer.body.push_back(CanonicalNode::makeLoop(std::move(scan)));
    sample.context = {CanonicalNode::makeLoop(std::move(outer))};
    const auto prog =
        prepareProgram(InputAPI::fromCanonical(sample), db, db.uarch());
    require(prog.instructions.size() == static_cast<size_t>(rows * 15));
    for (size_t i = 0; i < prog.instructions.size(); ++i) {
      const bool expected = rows > 1 && i % 3 == 0;
      require((prog.instructions[i].offsetUpdateId != 0) == expected);
    }
  }

  std::get<CanonicalInstruction>(vf.context[0].payload)
      .inputs[0]
      .memoryAccess->addressStateId.reset();
  require(!validateCanonicalVfInfo(vf).ok());

  AddressStateTracker tracker(3);
  tracker.notifyDispatch(0, {access("p", true)}, 100);
  require(!tracker.canDispatch({access("p", false)}, 102));
  require(tracker.canDispatch({access("p", false)}, 103));
  require(tracker.canDispatch({access("q", true)}, 100));
  tracker.notifyDispatch(1, {access("p", false)}, 103);
  require(tracker.canDispatch({access("p", true)}, 103));
  tracker.notifyDispatch(2, {access("p", true)}, 103);
  require(!tracker.canDispatch({access("p", true)}, 105));
  require(tracker.canDispatch({access("p", true)}, 106));
  require(tracker.dependencies({access("p", false)})[0].producerInstId == 2);
  require(AddressStateTracker().dependencies({access("p", true)}).empty());

  auto uarch = db.uarch();
  uarch.iduPostUpdateReadyLatency = 3;
  LoopControl loops(uarch, lowered);
  ValueStorageLookup values(lowered.values);
  IDU idu(uarch, db, loops, values);
  for (const auto &inst : lowered.instructions)
    idu.accept(inst);
  IDUDispatchBudget budget{68, 58, 24, 58, 3};
  auto noCredits = budget;
  noCredits.freePreg = 0;
  require(idu.dispatch(99, noCredits).empty());
  require(idu.dispatch(100, budget).size() == 1);
  require(idu.dispatch(100, budget).empty());
  require(idu.dispatch(102, budget).empty());
  require(idu.dispatch(103, budget).size() == 1);
  require(idu.dispatch(106, budget).size() == 1);
  require(idu.empty());
  require(idu.dispatchLog()[1].addressDependencies[0].producerDispatchCycle ==
          100);
  require(idu.addressBlockLog()[0].addressDependencies[0].readyCycle == 103);

  for (bool update : {false, true}) {
    LoopControl otherLoops(uarch, lowered);
    IDU independent(uarch, db, otherLoops, values);
    auto first = lowered.instructions[0];
    auto second = lowered.instructions[1];
    first.memoryAccesses = {access("p", update)};
    second.memoryAccesses = {access(update ? "q" : "p", update)};
    independent.accept(first);
    independent.accept(second);
    require(independent.dispatch(100, budget).size() == 2);
  }

  // Address availability is relative to the previous tail dispatch, not
  // to the first attempt at dispatching the load. Retries cannot restart it.
  for (const bool shared : {false, true}) {
    for (const bool nextRow : {false, true}) {
      LoopControl l(uarch, lowered);
      IDU unit(uarch, db, l, values);
      auto a = lowered.instructions[0];
      a.memoryAccesses.clear();
      a.memoryAccessViewCount = 0;
      a.iterStack = {0, 0};
      a.offsetUpdateId = 128;
      auto b = a;
      b.offsetUpdateId = shared ? 128 : 256;
      auto s = a;
      s.offsetUpdateId = 0;
      s.opView = s.opClassView = nullptr;
      s.op = "VSTS";
      s.opClass = "STORE";
      unit.accept(a);
      unit.accept(b);
      unit.accept(s);
      require(unit.dispatch(100, budget).size() == 3);
      a.iterStack = nextRow ? std::vector<int64_t>{1, 0}
                            : std::vector<int64_t>{0, 1};
      b.iterStack = a.iterStack;
      auto lead = a;
      lead.offsetUpdateId = 0;
      unit.accept(lead);
      unit.accept(a);
      unit.accept(b);
      if (nextRow) {
        require(unit.dispatch(101, budget).size() == 3);
      } else {
        require(unit.dispatch(101, budget).size() == 1);
        require(unit.dispatch(101, budget).empty());
        if (!shared)
          require(unit.dispatch(102, budget).empty());
        require(unit.dispatch(shared ? 102 : 103, budget).size() == 2);
      }
      require(unit.empty());
    }
  }
  // Reused spans can share one update across bases. A varying row
  // term makes a separate update, while a singleton row is constant.
  for (int rows : {1, 3}) {
    auto sample = vf;
    CanonicalLoop scan;
    scan.loopId = "scan";
    scan.induction = {"col", int64_t{0}, int64_t{64}};
    scan.count = int64_t{5};
    scan.body = sample.context;
    for (int i = 0; i < 3; ++i) {
      auto &mem = *std::get<CanonicalInstruction>(scan.body[i].payload)
                       .inputs[0].memoryAccess;
      mem = access("base", false);
      mem.offset = {64 * i, {{"col", 1}}};
      if (i == 1)
        mem.offset.terms.push_back({"row", 320});
    }
    CanonicalLoop row;
    row.loopId = "rows";
    row.induction.variableId = "row";
    row.count = int64_t{rows};
    row.body.push_back(CanonicalNode::makeLoop(std::move(scan)));
    CanonicalLoop batch;
    batch.loopId = "batches";
    batch.induction.variableId = "batch";
    batch.count = int64_t{2};
    batch.body.push_back(CanonicalNode::makeLoop(std::move(row)));
    sample.context = {CanonicalNode::makeLoop(std::move(batch))};
    const auto prog =
        prepareProgram(InputAPI::fromCanonical(sample), db, db.uarch());
    const auto &ops = prog.instructions;
    require(ops.size() == static_cast<size_t>(30 * rows));
    for (size_t i = 0; i < ops.size(); i += 3) {
      require(ops[i].offsetUpdateId != 0 && ops[i + 1].offsetUpdateId != 0);
      require(ops[i].offsetUpdateId == ops[i + 2].offsetUpdateId);
      require((ops[i].offsetUpdateId == ops[i + 1].offsetUpdateId) == (rows == 1));
    }
  }
  // With identical address dependencies IDU must give identical timing,
  // independent of the iteration coordinates used to describe the stream.
  auto checkOffsets = [&](int depth, int64_t width, int64_t latency,
                          int64_t expectedCycle) {
    const auto cfg = resolveUarch(uarch, {{"idu_offset_update_width", width},
                                         {"idu_offset_ready_latency", latency}});
    LoopControl l(cfg, lowered);
    IDU unit(cfg, db, l, values);
    auto a = lowered.instructions[0];
    a.memoryAccesses.clear();
    a.memoryAccessViewCount = 0;
    a.iterStack.assign(depth, 0);
    for (int step : {128, 256, 384}) {
      a.offsetUpdateId = step;
      unit.accept(a);
    }
    auto s = a;
    s.offsetUpdateId = 0;
    s.opView = s.opClassView = nullptr;
    s.op = "VSTS";
    s.opClass = "STORE";
    unit.accept(s);
    auto fourSlots = budget;
    fourSlots.issueBudget = 4;
    require(unit.dispatch(100, fourSlots).size() == 4);
    a.iterStack.back() = 1;
    a.offsetUpdateId = 128;
    unit.accept(a);
    require(unit.dispatch(expectedCycle - 1, budget).empty());
    require(unit.dispatch(expectedCycle, budget).size() == 1);
    require(unit.empty());
  };
  for (int depth : {1, 2, 3})
    checkOffsets(depth, 1, 2, 104);
  // Three distinct offsets take two batches at width two and one at three.
  checkOffsets(2, 2, 2, 103);
  checkOffsets(2, 3, 2, 102);
  checkOffsets(2, 2, 4, 105);
  std::cout << "IDU address forwarding and head-of-line tests passed\n";
}
