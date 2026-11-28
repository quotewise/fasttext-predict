/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <istream>
#include <string>

namespace fasttext {

enum class model_name : int { cbow = 1, sg, sup };
enum class loss_name : int { hs = 1, ns, softmax, ova };
// Header fields of a model file. load() reads them in file order; label and
// qout are not stored in the header but are needed at predict time.
class Args {
 public:
  Args();
  int dim;
  int ws;
  int epoch;
  int minCount;
  int neg;
  int wordNgrams;
  loss_name loss;
  model_name model;
  int bucket;
  int minn;
  int maxn;
  int lrUpdateRate;
  double t;
  std::string label;
  bool qout;

  void load(std::istream&);
};
} // namespace fasttext
