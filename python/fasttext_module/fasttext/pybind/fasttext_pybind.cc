/**
 * Copyright (c) 2017-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <args.h>
#include <fasttext.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <real.h>
#include <vector.h>
#include <cmath>
#include <iterator>
#include <sstream>
#include <stdexcept>

using namespace pybind11::literals;
namespace py = pybind11;

py::str castToPythonString(const std::string& s, const char* onUnicodeError) {
  PyObject* handle = PyUnicode_DecodeUTF8(s.data(), s.length(), onUnicodeError);
  if (!handle) {
    throw py::error_already_set();
  }

  // py::str's constructor from a PyObject assumes the string has been encoded
  // for python 2 and not encoded for python 3 :
  // https://github.com/pybind/pybind11/blob/ccbe68b084806dece5863437a7dc93de20bd9b15/include/pybind11/pytypes.h#L930
#if PY_MAJOR_VERSION < 3
  PyObject* handle_encoded =
      PyUnicode_AsEncodedString(handle, "utf-8", onUnicodeError);
  Py_DECREF(handle);
  handle = handle_encoded;
#endif

  py::str handle_str = py::str(handle);
  Py_DECREF(handle);
  return handle_str;
}

std::vector<std::pair<fasttext::real, py::str>> castToPythonString(
    const std::vector<std::pair<fasttext::real, std::string>>& predictions,
    const char* onUnicodeError) {
  std::vector<std::pair<fasttext::real, py::str>> transformedPredictions;

  for (const auto& prediction : predictions) {
    transformedPredictions.emplace_back(
        prediction.first,
        castToPythonString(prediction.second, onUnicodeError));
  }

  return transformedPredictions;
}

PYBIND11_MODULE(fasttext_pybind, m) {
  py::class_<fasttext::FastText>(m, "fasttext")
      .def(py::init<>())
      .def(
          "loadModel",
          [](fasttext::FastText& m, std::string s) { m.loadModel(s); })
      .def(
          "predict",
          // NOTE: text needs to end in a newline
          // to exactly mimic the behavior of the cli
          [](fasttext::FastText& m,
             const std::string text,
             int32_t k,
             fasttext::real threshold,
             const char* onUnicodeError) {
            std::vector<std::pair<fasttext::real, std::string>> predictions;
            {
              py::gil_scoped_release release;
              std::stringstream ioss(text);
              m.predictLine(ioss, predictions, k, threshold);
            }
            return castToPythonString(predictions, onUnicodeError);
          })
      .def(
          "multilinePredict",
          // NOTE: text needs to end in a newline
          // to exactly mimic the behavior of the cli
          [](fasttext::FastText& m,
             const std::vector<std::string>& lines,
             int32_t k,
             fasttext::real threshold,
             const char* onUnicodeError) {
            std::vector<std::vector<std::pair<fasttext::real, std::string>>>
                all(lines.size());
            {
              py::gil_scoped_release release;
              for (size_t i = 0; i < lines.size(); i++) {
                std::stringstream ioss(lines[i]);
                m.predictLine(ioss, all[i], k, threshold);
              }
            }
            std::vector<std::vector<py::str>> allLabels;
            std::vector<std::vector<fasttext::real>> allProbabilities;
            allLabels.reserve(all.size());
            allProbabilities.reserve(all.size());
            for (const auto& predictions : all) {
              std::vector<fasttext::real> probabilities;
              std::vector<py::str> labels;

              for (const auto& prediction : predictions) {
                probabilities.push_back(prediction.first);
                labels.push_back(
                    castToPythonString(prediction.second, onUnicodeError));
              }
              allLabels.push_back(labels);
              allProbabilities.push_back(probabilities);
            }

            return std::make_pair(allLabels, allProbabilities);
          })
      .def(
          "getVocab",
          [](fasttext::FastText& m, const char* onUnicodeError) {
            std::vector<py::str> vocab_list;
            std::vector<int64_t> vocab_freq;
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            vocab_freq = d->getCounts(fasttext::entry_type::word);
            for (int32_t i = 0; i < vocab_freq.size(); i++) {
              vocab_list.push_back(
                  castToPythonString(d->getWord(i), onUnicodeError));
            }
            return std::pair<std::vector<py::str>, std::vector<int64_t>>(
                vocab_list, vocab_freq);
          })
      .def(
          "getLabels",
          [](fasttext::FastText& m, const char* onUnicodeError) {
            std::vector<py::str> labels_list;
            std::vector<int64_t> labels_freq;
            std::shared_ptr<const fasttext::Dictionary> d = m.getDictionary();
            labels_freq = d->getCounts(fasttext::entry_type::label);
            for (int32_t i = 0; i < labels_freq.size(); i++) {
              labels_list.push_back(
                  castToPythonString(d->getLabel(i), onUnicodeError));
            }
            return std::pair<std::vector<py::str>, std::vector<int64_t>>(
                labels_list, labels_freq);
          })
      .def(
          "tokenize",
          [](fasttext::FastText& m, const std::string text) {
            py::gil_scoped_release release;
            std::vector<std::string> text_split;
            std::stringstream ioss(text);
            std::string token;
            while (!ioss.eof()) {
              while (fasttext::Dictionary::readWord(ioss, token)) {
                text_split.push_back(token);
              }
            }
            return text_split;
          })
      .def(
          "getWordId",
          [](fasttext::FastText& m, const std::string& word) {
            return m.getWordId(word);
          })
      .def(
          "getLabelId",
          [](fasttext::FastText& m, const std::string& label) {
            return m.getLabelId(label);
          })
      // upstream fills a buffer-protocol Vector for numpy; we return a list
      .def(
          "getWordVector",
          [](fasttext::FastText& m, const std::string word) {
            py::gil_scoped_release release;
            fasttext::Vector vec(m.getDimension());
            m.getWordVector(vec, word);
            return std::vector<fasttext::real>(
                vec.data(), vec.data() + vec.size());
          })
      .def(
          "getSentenceVector",
          [](fasttext::FastText& m, const std::string text) {
            py::gil_scoped_release release;
            fasttext::Vector vec(m.getDimension());
            std::stringstream ioss(text);
            m.getSentenceVector(ioss, vec);
            return std::vector<fasttext::real>(
                vec.data(), vec.data() + vec.size());
          })
      .def(
          "getNWords",
          [](fasttext::FastText& m) { return m.getDictionary()->nwords(); })
      .def("getDimension", [](fasttext::FastText& m) { return m.getDimension(); })
      .def("isQuant", [](fasttext::FastText& m) { return m.isQuant(); });
}
