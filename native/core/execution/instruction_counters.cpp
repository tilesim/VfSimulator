// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/core/execution/instruction_counters.h"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>

#include "native/core/execution/prepare.h"

namespace vfsim {
namespace {

bool mulTrip(int64_t mult, int64_t trips, int64_t *out) {
  const __int128 product = static_cast<__int128>(mult) * trips;
  if (product > INT64_MAX || product < INT64_MIN)
    return false;
  *out = static_cast<int64_t>(product);
  return true;
}

bool addCount(int64_t *dst, int64_t delta) {
  const __int128 sum = static_cast<__int128>(*dst) + delta;
  if (sum > INT64_MAX || sum < INT64_MIN)
    return false;
  *dst = static_cast<int64_t>(sum);
  return true;
}

// Same resolution the Expander uses for loop counts: literal, named parameter,
// or decimal string. A loop count that cannot be resolved is a hard failure, so
// the caller refuses the streamed route instead of counting a guessed trip
// total.
bool resolveCount(const CanonicalIntegerExpression &expr,
                  const std::unordered_map<std::string, int64_t> &params,
                  int64_t *out) {
  if (const auto *value = std::get_if<int64_t>(&expr)) {
    *out = *value;
    return true;
  }
  const auto &text = std::get<std::string>(expr);
  if (auto it = params.find(text); it != params.end()) {
    *out = it->second;
    return true;
  }
  size_t consumed = 0;
  try {
    const int64_t parsed = std::stoll(text, &consumed, 10);
    if (consumed == text.size()) {
      *out = parsed;
      return true;
    }
  } catch (...) {
  }
  return false;
}

bool countNodes(const std::vector<CanonicalNode> &nodes, int64_t mult,
                int64_t depth,
                const std::unordered_map<std::string, int64_t> &params,
                InstructionCounters *out) {
  for (const auto &node : nodes) {
    if (const auto *loop =
            std::get_if<std::shared_ptr<const CanonicalLoop>>(&node.payload)) {
      if (loop == nullptr || !*loop)
        return false;
      int64_t trips = 0;
      if (!resolveCount((*loop)->count, params, &trips) || trips < 0)
        return false;
      // The Expander emits one body copy per trip: unroll only reorders the
      // same count, and a membar-forced unroll of 1 changes nothing. A
      // zero-trip loop emits nothing at all.
      if (trips == 0)
        continue;
      int64_t inner = 0;
      if (!mulTrip(mult, trips, &inner))
        return false;
      // A block-repeat template is not a dynamic logical loop: the eager
      // expander skips its wrapper frame, so its preheader ops must stay at the
      // enclosing depth instead of counting as loopLoads/loopVectorDups.
      const int64_t innerDepth = depth + ((*loop)->blockRepeat ? 0 : 1);
      if (!countNodes((*loop)->body, inner, innerDepth, params, out))
        return false;
      continue;
    }
    const auto *inst = std::get_if<CanonicalInstruction>(&node.payload);
    if (inst == nullptr)
      continue; // MEMBAR emits no counted opcode
    const std::string &opcode = inst->opcode;
    if (opcode == "VCADD" || opcode == "VCMIN" || opcode == "VCMAX") {
      if (!addCount(&out->horizontalReductions, mult))
        return false;
    }
    if ((opcode == "VLDS" || opcode == "PLDS") && depth > 0) {
      if (!addCount(&out->loopLoads, mult))
        return false;
    }
    if (opcode == "PSET_B8" || opcode == "PSET_B16" || opcode == "PSET_B32") {
      if (!addCount(&out->predicateSets, mult))
        return false;
    }
    if (opcode == "VDUP" || opcode == "VDUPS") {
      if (!addCount(&out->vectorDups, mult))
        return false;
      if (depth > 0 && !addCount(&out->loopVectorDups, mult))
        return false;
    }
  }
  return true;
}

} // namespace

InstructionCounters countInstructionCounters(
    const CanonicalVfInfo &model,
    const std::vector<CanonicalNode> &postLicmContext, bool *ok) {
  InstructionCounters out;
#ifdef VFSIM_ABLATE_INVARIANT
  // The ablator rewrites every emitted instruction to VADD, so none of the five
  // predicates can match. The eager oracle sees the same VADD stream; counters
  // must therefore be exactly zero. This macro is OFF in production builds.
  if (ok != nullptr)
    *ok = true;
  return out;
#else
  const bool counted = countNodes(postLicmContext, 1, 0, model.params, &out);
  if (ok != nullptr)
    *ok = counted;
  if (!counted)
    return InstructionCounters{};
  return out;
#endif
}

InstructionCounters countMaterialisedInstructionCounters(
    const PreparedProgram &program) {
  InstructionCounters out;
  for (const auto &inst : program.instructions) {
    if (inst.op == "VCADD" || inst.op == "VCMIN" || inst.op == "VCMAX")
      ++out.horizontalReductions;
    if ((inst.op == "VLDS" || inst.op == "PLDS") && !inst.iterStack.empty())
      ++out.loopLoads;
    if (inst.op == "PSET_B8" || inst.op == "PSET_B16" || inst.op == "PSET_B32")
      ++out.predicateSets;
    if (inst.op == "VDUP" || inst.op == "VDUPS") {
      ++out.vectorDups;
      if (!inst.iterStack.empty())
        ++out.loopVectorDups;
    }
  }
  return out;
}

} // namespace vfsim
