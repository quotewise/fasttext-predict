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
   a list of texts gives a list for each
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

Differences from fasttext
-------------------------

This package derives from Alexandre Flament's
`fasttext-predict <https://pypi.org/project/fasttext-predict/>`__ (its
repository, searxng/fasttext-predict, no longer exists), a trimmed copy
of fasttext 0.9.2. The trim removed numpy and the code that needed it.
The inference methods that only needed numpy for their return type are
restored here, returning lists. Their outputs match the official
fasttext build.
