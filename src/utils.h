/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "real.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__clang__) || defined(__GNUC__)
#define FASTTEXT_DEPRECATED(msg) __attribute__((__deprecated__(msg)))
#elif defined(_MSC_VER)
#define FASTTEXT_DEPRECATED(msg) __declspec(deprecated(msg))
#else
#define FASTTEXT_DEPRECATED(msg)
#endif

namespace fasttext {

using Predictions = std::vector<std::pair<real, int32_t>>;

// Model files may be truncated, corrupted or hostile: every load step checks
// the stream and validates sizes before trusting them.
[[noreturn]] inline void invalidModel(const std::string& why) {
  throw std::invalid_argument("Invalid model file: " + why);
}

inline void checkStream(const std::istream& in, const char* section) {
  if (!in) {
    invalidModel(std::string("truncated or unreadable ") + section);
  }
}

// Reads a serialized bool; any byte other than 0 or 1 is corruption.
inline bool readBool(std::istream& in, const char* section) {
  char c = 0;
  in.read(&c, 1);
  checkStream(in, section);
  if (c != 0 && c != 1) {
    invalidModel(std::string("bad flag in ") + section);
  }
  return c == 1;
}

// Bytes left in a seekable stream, or INT64_MAX if it cannot tell.
inline int64_t remainingBytes(std::istream& in) {
  const std::streampos pos = in.tellg();
  if (pos < 0) {
    return std::numeric_limits<int64_t>::max();
  }
  in.seekg(0, std::ios::end);
  const std::streampos end = in.tellg();
  in.seekg(pos);
  return end < pos ? 0 : int64_t(end - pos);
}

// Refuse to allocate for `count` elements of `size` bytes unless the file can
// actually hold them, so a tiny file cannot request gigabytes.
inline void checkAvailable(
    std::istream& in,
    int64_t count,
    int64_t size,
    const char* section) {
  if (count < 0 || (count > 0 && count > remainingBytes(in) / size)) {
    invalidModel(std::string("truncated or oversized ") + section);
  }
}

} // namespace fasttext
