fasttext-predict
================

Python package for
`fasttext <https://github.com/facebookresearch/fastText>`__ inference,
with no external dependency (numpy is not a dependency):

-  load a trained model and use it: predictions, labels, vocabulary,
   word and sentence vectors
-  training, quantization, saving, evaluation (``test``), nearest
   neighbours and analogies are removed
-  methods that returned numpy arrays return plain Python lists instead
-  safe to point at untrusted or damaged model files, thread-safe,
   free-threading ready, typed
-  wheels for various architectures using GitHub workflows

Usage
-----

.. code:: sh

   uv add fasttext-predict-v2

.. code:: python

   import fasttext
   model = fasttext.load_model('lid.176.ftz')
   result = model.predict('Fondant au chocolat et tarte aux myrtilles')

See https://fasttext.cc/docs/en/language-identification.html

API
---

The kept methods have the same names and arguments as upstream fasttext.

-  ``model.predict(text, k=1, threshold=0.0)``: ``(labels, probabilities)``;
   ``k=-1`` returns every label; a list of texts gives a list for each
-  ``model.get_labels(include_freq=False)``: labels, most frequent first;
   ``(labels, counts)`` with ``include_freq``
-  ``model.get_words(include_freq=False)``: vocabulary; ``(words, counts)``
   with ``include_freq``
-  ``model.get_word_id(word)``, ``model.get_label_id(label)``: index in the
   dictionary, or ``-1``
-  ``model.get_word_vector(word)``: list of floats (also ``model[word]``)
-  ``model.get_sentence_vector(text)``: list of floats
-  ``model.get_dimension()``, ``model.is_quantized()``: vector size, whether
   the model is quantized (``.ftz``)
-  ``model.words``, ``model.labels``, ``word in model``: cached vocabulary
   and labels
-  ``fasttext.tokenize(text)``: tokens, as fasttext splits them

The package ships type annotations (``py.typed``).

Threads
-------

A loaded model can be shared by any number of threads. Every method only
reads it.

-  On regular CPython, ``predict``, ``get_sentence_vector`` and ``tokenize``
   release the GIL for calls with at least 150 bytes of text, and batch
   ``predict`` releases it when its lines total that much. Below that,
   handing the GIL back and forth costs more than the work. For many short
   texts, split them into batches across a thread pool.
-  On free-threaded CPython (3.14t, wheels included), there is no GIL and
   single calls scale across threads too.

Loading untrusted models
------------------------

``load_model`` checks every size, index and flag it reads before using it.
A truncated, corrupted or crafted file raises
``ValueError("Invalid model file: ...")`` instead of hanging, crashing or
reading out of bounds. This is tested by truncating models at every byte,
corrupting each header field, and fuzzing with mutated files under
AddressSanitizer. A well-formed model can still be as large as its file
says, so cap file sizes yourself if memory matters.

Differences from upstream
-------------------------

This is a fork of
`snapADDY/fasttext-predict <https://github.com/snapADDY/fasttext-predict>`__,
which repackaged Alexandre Flament's fasttext-predict, itself a trimmed
copy of fasttext 0.9.2. The trim removed numpy and the code that needed
it. This fork restored the inference methods that only needed numpy for
their return type, now returning lists. Their outputs match the official
fasttext build, except for the deliberate fix below.

-  **Probabilities are exact.** Official fasttext returns each probability
   plus 1e-5, so confident predictions come back as 1.00001, and on
   hierarchical-softmax models (such as ``lid.176``) labels under 1e-5 are
   dropped even with ``threshold=0`` (``k=-1`` returned 167 of 176 labels).
   This package returns the true probability, at most 1.0, and ``k=-1``
   returns every label. Values differ from official fasttext by about 1e-5.
-  Loading a model trained with negative-sampling loss (the default for
   unsupervised models, and Facebook's published ``cc.*`` vectors) skips a
   training-only table, using about 100 MB less memory.
-  ``predict`` on a single string returns ``((), ())`` when nothing passes
   the threshold.
-  ``get_word_vector`` on a label treats it as an out-of-vocabulary string.
   Official fasttext uses the label's id as a matrix row, which returns an
   unrelated vector, or reads past the matrix on models without subwords.

Development
-----------

.. code:: sh

   uv sync               # builds the extension; after C++ changes: uv sync --reinstall-package fasttext-predict-v2
   pytest                # add -m "not network" to skip the lid.176 download
   mypy                  # strict, configured in pyproject.toml

The test models in ``tests/fixtures/`` and their expected outputs come
from the official fasttext build. ``tests/fixtures/generate.py`` explains
how to regenerate them.
