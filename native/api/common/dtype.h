// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
#pragma once

#include <string_view>

namespace vfsim {
// Storage width for canonical dtype names. Packed pairs occupy one byte.
// Frontends normalize their own aliases before calling this function.
inline constexpr int canonicalDtypeElementBytes(std::string_view dtype) {
  if (dtype == "fp32" || dtype == "b32" || dtype == "int32" ||
      dtype == "uint32")
    return 4;
  if (dtype == "fp16" || dtype == "b16" || dtype == "bf16" ||
      dtype == "int16" || dtype == "uint16")
    return 2;
  if (dtype == "int8" || dtype == "uint8" || dtype == "f8e4m3" ||
      dtype == "f8e5m2" || dtype == "f8e8m0" || dtype == "hif8" ||
      dtype == "f4e1m2x2" || dtype == "f4e2m1x2" || dtype == "s4x2")
    return 1;
  if (dtype == "int64" || dtype == "uint64")
    return 8;
  return 0;
}
} // namespace vfsim
