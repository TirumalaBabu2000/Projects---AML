# Tokenization Exercise

This document explains the code in [`Tokenization_Excercise.py`](./Tokenization_Excercise.py) and the four NLTK tokenization methods used there.

## What is tokenization?

Tokenization is the process of splitting text into smaller units called *tokens*. Depending on the task, tokens can be sentences, words, or punctuation marks. Tokenization is often an early step in natural language processing (NLP).

## The sample text

The script stores its text in the variable `corpus`:

```python
corpus = "This is a sample sentence for tokenization. Let's see how it works! We will use NLTK to tokenize this text into words and sentences. Tokenization is an essential step in natural language processing."
```

The corpus contains four sentences. The script applies different tokenizers to this same text so their results can be compared.

## The tokenizers

### `sent_tokenize`

`sent_tokenize(corpus)` splits a text into sentences and returns a list of sentence strings. NLTK uses its Punkt sentence-tokenization model to decide where sentence boundaries occur.

For this corpus, the result is:

```text
[
  "This is a sample sentence for tokenization.",
  "Let's see how it works!",
  "We will use NLTK to tokenize this text into words and sentences.",
  "Tokenization is an essential step in natural language processing."
]
```

The ending punctuation remains attached to each sentence.

### `word_tokenize`

`word_tokenize(corpus)` splits text into word-like tokens and punctuation tokens. By default, it first uses sentence tokenization and then applies NLTK's Treebank-style word tokenizer. This is a commonly used general-purpose choice.

For example, `"Let's"` is split into `"Let"` and `"'s"`, while `"!"` is its own token:

```text
["Let", "'s", "see", "how", "it", "works", "!"]
```

### `wordpunct_tokenize`

`wordpunct_tokenize(corpus)` separates tokens at punctuation characters. Punctuation is returned as separate tokens, and this tokenizer does not need a sentence model to split the input.

For example, it splits `"Let's"` into three tokens:

```text
["Let", "'", "s"]
```

This punctuation-based approach is simple, but it can split contractions more aggressively than `word_tokenize`.

### `TreebankWordTokenizer`

`TreebankWordTokenizer()` creates a tokenizer object. Calling its `.tokenize(corpus)` method applies NLTK's Treebank word-tokenization rules directly.

It handles common English contractions similarly to `word_tokenize`, splitting `"Let's"` into `"Let"` and `"'s"`. Its exact punctuation behavior can differ: in this example, it keeps the period attached to `"tokenization."` and `"sentences."`.

Unlike the default `word_tokenize` call, using `TreebankWordTokenizer` directly does not first split the input into sentences.

## How the script works

1. The `from nltk import ...` line imports the four tokenizer functions/classes.
2. The `corpus` variable holds the text that will be analyzed.
3. `sentences = sent_tokenize(corpus)` creates a list of sentences. The first `for` loop prints each sentence.
4. `words = word_tokenize(corpus)` creates a list of tokens from the whole corpus. The next loop prints each token.
5. The following loop calls `word_tokenize(sentence)` for each sentence already found. It prints the tokens grouped by sentence.
6. `wordpunct_tokenize(corpus)` creates and prints tokens using the punctuation-based method.
7. The final two lines create a `TreebankWordTokenizer` object, tokenize the corpus with it, and print those tokens.

In each `for` loop, `enumerate(...)` supplies both a zero-based index (`i`) and the current item. The script prints `i + 1` so the displayed sentence and word numbers start at 1.

## Error encountered: `Resource 'punkt_tab' not found`

The script's call to `sent_tokenize`—and the default `word_tokenize` call—requires NLTK's Punkt data. In NLTK 3.10.4, the needed resource is named `punkt_tab`. Installing the NLTK Python package alone does not necessarily download this separate data resource.

Download it once using the same Python environment that runs the script:

```bash
"/Users/tirumala/Documents/Projects - AIML/.venv/bin/python" -m nltk.downloader punkt_tab
```

Alternatively, run this in that environment:

```python
import nltk
nltk.download("punkt_tab")
```

Then run `Tokenization_Excercise.py` again. If the error remains, confirm that VS Code is running the script with the same `.venv` interpreter used for the download. The direct `TreebankWordTokenizer` and `wordpunct_tokenize` calls do not require `punkt_tab`; the sentence tokenizer does.
