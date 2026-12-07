// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
//
// Parametric models of the deep loop-nesting canonical programs.
//
// These used to be twelve generated JSON fixtures under tests/deep_stream_fixtures.
// The programs are ordinary canonical IR, so they are built here directly from
// two families:
//   * flat:    one memory load per level whose address depends on every enclosing
//              induction variable, so LICM cannot hoist it out of any level and
//              the post-LICM structure keeps the full depth;
//   * carried: one accumulator per level, each carried into the next level (the
//              carried entry of loop k+1 is the back-edge value of loop k), so
//              every loop has a binding distance of one iteration and the
//              abstract representative classes are the six-class form.
// Callers run the result through InputAPI::fromCanonical like any other input.
#pragma once
#include "native/api/common/schema.h"
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vfsim::deep_test {

inline CanonicalValue value(std::string definitionId, std::string logicalId,
                            CanonicalStorageKind storage, std::string dtype,
                            std::vector<int64_t> shape = {},
                            std::optional<std::string> producer = std::nullopt,
                            std::optional<std::string> storageObject =
                                std::nullopt) {
  CanonicalValue item;
  item.definitionId = std::move(definitionId);
  item.logicalId = std::move(logicalId);
  item.storage = storage;
  item.dtype = std::move(dtype);
  item.shape = std::move(shape);
  item.producerNodeId = std::move(producer);
  item.storageObjectId = std::move(storageObject);
  return item;
}

inline CanonicalAffineExpression addressOf(int levels) {
  CanonicalAffineExpression offset;
  for (int level = 0; level < levels; ++level)
    offset.terms.push_back({"i" + std::to_string(level), 64});
  return offset;
}

inline CanonicalInstruction loadInstruction(int level, int levels) {
  CanonicalMemoryAccess access;
  access.baseObjectId = "ub.mem";
  access.offset = addressOf(levels);
  access.accessKind = CanonicalAccessKind::Read;
  access.span = int64_t{64};
  CanonicalInstruction instruction;
  instruction.instructionId = "vload." + std::to_string(level);
  instruction.opcode = "VLDS";
  instruction.instructionClass = CanonicalInstructionClass::Load;
  instruction.form = "fp32";
  instruction.inputs.push_back({"mem.in", CanonicalOperandRole::Memory,
                                std::string("fp32"), access});
  instruction.outputs.push_back({"v.load." + std::to_string(level),
                                 CanonicalOperandRole::Destination,
                                 std::string("fp32"), std::nullopt});
  return instruction;
}

inline CanonicalInstruction addInstruction(int level, const std::string &left,
                                           const std::string &output) {
  CanonicalInstruction instruction;
  instruction.instructionId = "vadd." + std::to_string(level);
  instruction.opcode = "VADD";
  instruction.instructionClass = CanonicalInstructionClass::Compute;
  instruction.form = "fp32";
  instruction.inputs.push_back(
      {left, CanonicalOperandRole::Source, std::string("fp32"), std::nullopt});
  instruction.inputs.push_back({"r.hs", CanonicalOperandRole::Source,
                                std::string("fp32"), std::nullopt});
  instruction.outputs.push_back(
      {output, CanonicalOperandRole::Destination, std::string("fp32"),
       std::nullopt});
  return instruction;
}

inline CanonicalNode loopNode(int level, int64_t count,
                              std::vector<CanonicalNode> body,
                              std::vector<CanonicalLoopCarriedValue> carried =
                                  {}) {
  CanonicalLoop loop;
  loop.loopId = "loop." + std::to_string(level);
  loop.induction.variableId = "i" + std::to_string(level);
  loop.count = count;
  loop.carriedValues = std::move(carried);
  loop.body = std::move(body);
  return CanonicalNode::makeLoop(std::move(loop));
}

inline CanonicalVfInfo baseVfInfo(std::string name) {
  CanonicalVfInfo vf;
  vf.schemaVersion = 1;
  vf.params = {{"ROWS", 4}};
  vf.source = {{"format", "generated-deep-nesting-fixture"},
               {"name", std::move(name)}};
  return vf;
}

// One load per level; every load depends on all enclosing induction variables.
// extra_add appends a compute at every level (independent arithmetic, hop 0).
inline CanonicalVfInfo flatDeep(std::string name, std::vector<int64_t> counts,
                                 bool extraAdd) {
  CanonicalVfInfo vf = baseVfInfo(std::move(name));
  const int depth = static_cast<int>(counts.size());
  CanonicalStorageObject memory;
  memory.objectId = "ub.mem";
  memory.storage = CanonicalStorageKind::UB;
  memory.shape = {4096};
  vf.storageObjects.emplace("ub.mem", memory);
  vf.values.emplace("mem.in",
                    value("mem.in", "mem", CanonicalStorageKind::UB, "fp32",
                          {64}, std::nullopt, std::string("ub.mem")));
  vf.values.emplace("r.hs",
                    value("r.hs", "rhs", CanonicalStorageKind::Register, "fp32"));
  std::optional<CanonicalNode> node;
  for (int level = depth - 1; level >= 0; --level) {
    std::vector<CanonicalNode> body;
    body.push_back(CanonicalNode::makeInstruction(
        loadInstruction(level, level + 1)));
    vf.values.emplace(
        "v.load." + std::to_string(level),
        value("v.load." + std::to_string(level), "ld" + std::to_string(level),
              CanonicalStorageKind::Register, "fp32", {64},
              std::string("vload." + std::to_string(level))));
    if (extraAdd) {
      const std::string output = "o.add." + std::to_string(level);
      body.push_back(CanonicalNode::makeInstruction(addInstruction(
          level, "v.load." + std::to_string(level), output)));
      vf.values.emplace(
          output, value(output, "add" + std::to_string(level),
                        CanonicalStorageKind::Register, "fp32", {64},
                        std::string("vadd." + std::to_string(level))));
    }
    if (node)
      body.push_back(std::move(*node));
    node = loopNode(level, counts[static_cast<size_t>(level)], std::move(body));
  }
  vf.context.push_back(std::move(*node));
  return vf;
}

// One accumulator per level; level k+1's entry is level k's back-edge value, so
// every loop has a binding distance of one iteration.
inline CanonicalVfInfo carriedDeep(std::string name,
                                    std::vector<int64_t> counts) {
  CanonicalVfInfo vf = baseVfInfo(std::move(name));
  const int depth = static_cast<int>(counts.size());
  vf.values.emplace(
      "r.hs", value("r.hs", "rhs", CanonicalStorageKind::Register, "fp32"));
  std::optional<CanonicalNode> node;
  for (int level = depth - 1; level >= 0; --level) {
    const std::string back = "acc." + std::to_string(level) + ".back";
    const std::string exit = "acc." + std::to_string(level) + ".exit";
    const std::string entry =
        level == 0 ? "acc.0.entry"
                   : "acc." + std::to_string(level - 1) + ".back";
    vf.values.emplace(back, value(back, "acc" + std::to_string(level),
                                  CanonicalStorageKind::Register, "fp32", {},
                                  std::string("vadd." + std::to_string(level))));
    vf.values.emplace(
        exit, value(exit, "acc" + std::to_string(level),
                    CanonicalStorageKind::Register, "fp32", {},
                    std::string("loop." + std::to_string(level))));
    if (level == 0)
      vf.values.emplace(entry, value(entry, "acc0",
                                     CanonicalStorageKind::Register, "fp32"));
    std::vector<CanonicalNode> body;
    body.push_back(CanonicalNode::makeInstruction(
        addInstruction(level, entry, back)));
    if (node)
      body.push_back(std::move(*node));
    CanonicalLoopCarriedValue accumulator;
    accumulator.logicalId = "acc" + std::to_string(level);
    accumulator.entryValueId = entry;
    accumulator.backEdgeValueId = back;
    accumulator.exitValueId = exit;
    node = loopNode(level, counts[static_cast<size_t>(level)], std::move(body),
                    {std::move(accumulator)});
  }
  vf.context.push_back(std::move(*node));
  return vf;
}

} // namespace vfsim::deep_test
