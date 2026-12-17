// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#ifndef VFSIM_API_NATIVE_COMMON_INSTRUCTION_CATALOG_H
#define VFSIM_API_NATIVE_COMMON_INSTRUCTION_CATALOG_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vfsim {

enum class CatalogInstructionClass { Load, Store, Compute, Control };
enum class CatalogOperandDirection { Input, Output, ReadWrite, Ignore };
enum class CatalogArgumentKind {
  Register,
  UB,
  Scalar,
  Predicate,
  Config,
  RegisterOrScalar,
  AlignState
};

struct NativeOperandSpec {
  std::string name;
  int argumentIndex = 0;
  CatalogOperandDirection direction = CatalogOperandDirection::Input;
  std::string role;
  CatalogArgumentKind kind = CatalogArgumentKind::Register;
  bool optional = false;
  bool allowIntegerExpression = false;
  std::string postUpdateDeltaEncoding;
  int postUpdateDeltaBitOffset = 0;
  int postUpdateDeltaBitWidth = 0;
  int postUpdateDeltaUnitBytes = 0;
  std::unordered_set<std::string> allowedValues;
  std::unordered_set<std::string> allowedDtypes;
  std::unordered_map<std::string, std::unordered_set<std::string>>
      allowedValuesByForm;
};

struct NativeCallVariant {
  int argumentCount = 0;
  std::unordered_map<int, std::unordered_set<std::string>> argumentValues;
};

struct NativeInstructionSpec {
  std::string opcode;
  CatalogInstructionClass instructionClass = CatalogInstructionClass::Compute;
  std::string signature;
  std::string formRule;
  std::string fixedForm;
  bool virtualOpcode = false;
  bool pure = false;
  std::string alignStateOperation;
  int alignStateArgumentIndex = -1;
  std::unordered_set<std::string> forms;
  std::unordered_map<std::string, std::string> specializations;
  std::vector<NativeOperandSpec> operands;
  std::vector<NativeCallVariant> callVariants;
  int memorySpan = 0;
  int64_t ubTransferBytes = 0;
  bool usesSpecialLoadSlot = false;
  std::string forwardingOpcode;
  std::unordered_map<std::string, int64_t> implicitPostUpdateBytes;
  std::unordered_map<std::string, int64_t> memorySpanByForm;
  int memoryAddressUnitBytes = 0;
};

class InstructionCatalog {
public:
  std::string canonicalOpcode(const std::string &opcode) const;
  std::string specializeOpcode(const std::string &opcode,
                               const std::string &form) const;
  const NativeInstructionSpec *lookup(const std::string &opcode) const;
  const NativeInstructionSpec *lookupMemoryMode(const std::string &opcode,
                                                const std::string &mode) const;

private:
  friend const InstructionCatalog &defaultInstructionCatalog();
  InstructionCatalog();

  std::unordered_map<std::string, NativeInstructionSpec> specs_;
  std::unordered_map<std::string, NativeInstructionSpec> memoryModes_;
  std::unordered_map<std::string, std::string> aliases_;
};

const InstructionCatalog &defaultInstructionCatalog();

} // namespace vfsim

#endif // VFSIM_API_NATIVE_COMMON_INSTRUCTION_CATALOG_H
