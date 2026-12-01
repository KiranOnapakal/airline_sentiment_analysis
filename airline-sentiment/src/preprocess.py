"""
preprocess.py
-------------
Text cleaning for tweets. Two pipelines are provided:

1. `clean_classical`  - for bag-of-words / TF-IDF models (Naive Bayes, LR, SVM)
   repair dataset artefacts -> html-unescape -> lowercase -> remove URLs & @mentions -> strip '#'
   -> map emoticons to tokens -> expand contractions -> tokenize
   -> drop punctuation & numbers -> remove stop words (KEEPING negations)
   -> POS-aware WordNet lemmatisation

2. `clean_neural`     - for embedding-based neural networks (BiLSTM, Transformer)
   Mirrors the preprocessing used to train GloVe-Twitter (Pennington et al.,
   2014) so tokens line up with the pre-trained vocabulary: <user>, <url>,
   <hashtag>, <number>, <smile>, ... Stop words and punctuation such as "!"
   are KEPT because sequence models use word order and emphasis.

`clean_classical` exposes switches so the ablation study in
`train_classical.py` can measure the effect of each step.

Requires NLTK data: stopwords, wordnet, omw-1.4, averaged_perceptron_tagger_eng
(see README -> "Setup").
"""
import html
import re
from functools import lru_cache

from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

# --------------------------------------------------------------------------- #
# Resources
# --------------------------------------------------------------------------- #
_TOKENIZER = TweetTokenizer(preserve_case=False, reduce_len=True)  # "soooo" -> "sooo"
_LEMMATIZER = WordNetLemmatizer()

# Negations and contrast words carry sentiment ("not happy", "no help",
# "but") - the default NLTK list would delete them, so we keep them.
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "nobody",
             "nowhere", "neither", "cannot", "without", "but", "against",
             "very", "too", "only", "again"}
STOPWORDS_FULL = set(stopwords.words("english"))
STOPWORDS_KEEP_NEG = STOPWORDS_FULL - NEGATIONS
# Function words with no sentiment or target information
STOPWORDS_LIGHT = {"a", "an", "the", "of", "to", "in", "on", "at", "for", "from",
                   "by", "with", "about", "into", "and", "or", "as", "than", "then",
                   "so", "such", "this", "that", "these", "those"}

# Regular expressions
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_MENTION = re.compile(r"@\w+")
RE_HASHTAG = re.compile(r"#(\w+)")
RE_NUMBER = re.compile(r"\b\d+(?:[.,:]\d+)*\b")
RE_ALPHA = re.compile(r"^[a-z_]+$")

# Emoticons -> sentiment tokens (applied before punctuation is stripped)
EMOTICONS = {
    "emopos": [r":-?\)+", r":-?d\b", r";-?\)", r"=\)", r":-?p\b", r"\(:", r"<3"],
    "emoneg": [r":-?\(+", r":'\(", r"\):", r">:\(", r":-?/(?!/)", r"d:"],
}
_EMO_RE = {tok: re.compile("|".join(pats), re.IGNORECASE) for tok, pats in EMOTICONS.items()}

CONTRACTIONS = [
    (r"won['’]t", "will not"), (r"can['’]t", "can not"), (r"shan['’]t", "shall not"),
    (r"n['’]t\b", " not"), (r"['’]re\b", " are"), (r"['’]m\b", " am"),
    (r"['’]ll\b", " will"), (r"['’]ve\b", " have"), (r"['’]d\b", " would"),
    (r"['’]s\b", ""),
]
_CONTR_RE = [(re.compile(p, re.IGNORECASE), r) for p, r in CONTRACTIONS]


# --------------------------------------------------------------------------- #
# Data-quality repair
# The public release of this dataset was produced with a careless find/replace
# that turned every "late" into "Late Flight" and every "cancel" into
# "Cancelled Flight", giving tokens such as "Cancelled Flightled" (=cancelled)
# and "Late Flightr" (=later). We invert that replacement before cleaning.
# --------------------------------------------------------------------------- #
_REPAIRS = [(re.compile(r"Late Flight"), "late"),
            (re.compile(r"Cancelled Flight"), "cancel")]


def repair_text(text: str) -> str:
    """Undo the 'Late Flight' / 'Cancelled Flight' corruption in the raw tweets."""
    for rx, rep in _REPAIRS:
        text = rx.sub(rep, text)
    return text


def _is_emoji(tok: str) -> bool:
    """True for pictographic emoji (they are strong sentiment cues)."""
    return any(ord(ch) >= 0x2600 for ch in tok)


def expand_contractions(text: str) -> str:
    for pat, rep in _CONTR_RE:
        text = pat.sub(rep, text)
    return text


@lru_cache(maxsize=100_000)
def _lemma(word: str, tag: str) -> str:
    """Map Penn-Treebank tag -> WordNet POS, then lemmatise (cached)."""
    pos = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)
    return _LEMMATIZER.lemmatize(word, pos)


# --------------------------------------------------------------------------- #
# Pipeline 1: classical models
# --------------------------------------------------------------------------- #
def clean_classical(text: str, remove_stopwords: str = "keep_negations",
                    lemmatize: bool = True, remove_mentions: bool = True) -> str:
    """
    Parameters
    ----------
    remove_stopwords : {"none", "all", "keep_negations", "light"}
        "all" uses the full NLTK list (which deletes 'not', 'no', ...);
        "keep_negations" = NLTK list minus negation/intensity words;
        "light" removes only articles, prepositions and conjunctions
        (pronouns, auxiliaries and negations are kept).
    lemmatize : bool
        POS-aware WordNet lemmatisation ("delayed" -> "delay", "flights" -> "flight").
    remove_mentions : bool
        Airline handles (@united) identify the *company*, not the sentiment.
        Removing them stops the model learning "airline X is usually negative".
    Returns a single whitespace-joined string ready for a TF-IDF vectoriser.
    """
    t = repair_text(html.unescape(str(text)))
    t = RE_URL.sub(" ", t)
    t = (RE_MENTION.sub(" ", t) if remove_mentions
         else RE_MENTION.sub(lambda m: " at_" + re.sub(r"\W|\d", "", m.group()[1:]).lower() + " ", t))
    t = RE_HASHTAG.sub(r" \1 ", t)                     # "#fail" -> "fail"
    for tok, rx in _EMO_RE.items():
        t = rx.sub(f" {tok} ", t)
    t = expand_contractions(t.lower())

    tokens = _TOKENIZER.tokenize(t)
    # keep alphabetic words, the emoticon tokens and emoji; drop punctuation/numbers
    tokens = [w for w in tokens if RE_ALPHA.match(w) or _is_emoji(w)]

    if remove_stopwords == "all":
        tokens = [w for w in tokens if w not in STOPWORDS_FULL]
    elif remove_stopwords == "keep_negations":
        tokens = [w for w in tokens if w not in STOPWORDS_KEEP_NEG]
    elif remove_stopwords == "light":
        tokens = [w for w in tokens if w not in STOPWORDS_LIGHT]

    if lemmatize and tokens:
        tokens = [_lemma(w, tag) if RE_ALPHA.match(w) else w
                  for w, tag in pos_tag(tokens)]
    return " ".join(tokens)


# --------------------------------------------------------------------------- #
# Pipeline 2: neural models (GloVe-Twitter compatible)
# --------------------------------------------------------------------------- #
_GLOVE_EMO = [
    (re.compile(r"[8:=;]['`\-]?[)d]+|[(d]+['`\-]?[8:=;]", re.I), " <smile> "),
    (re.compile(r"[8:=;]['`\-]?p+", re.I), " <lolface> "),
    (re.compile(r"[8:=;]['`\-]?\(+|\)+['`\-]?[8:=;]"), " <sadface> "),
    (re.compile(r"[8:=;]['`\-]?[/|l*]"), " <neutralface> "),
    (re.compile(r"<3"), " <heart> "),
]


def clean_neural(text: str) -> list:
    """Return a token list in GloVe-Twitter style (stop words & '!' kept)."""
    t = repair_text(html.unescape(str(text)))
    t = RE_URL.sub(" <url> ", t)
    t = RE_MENTION.sub(" <user> ", t)
    for rx, rep in _GLOVE_EMO:
        t = rx.sub(rep, t)
    t = RE_HASHTAG.sub(r" <hashtag> \1 ", t)
    t = RE_NUMBER.sub(" <number> ", t)
    t = expand_contractions(t.lower())
    tokens = _TOKENIZER.tokenize(t)
    # TweetTokenizer splits "<user>" into "<", "user", ">" - re-join them
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] == "<" and i + 2 < len(tokens) and tokens[i + 2] == ">":
            out.append(f"<{tokens[i + 1]}>"); i += 3
        else:
            out.append(tokens[i]); i += 1
    # drop bare punctuation except the emotionally loaded '!' and '?'
    return [w for w in out if w.isalnum() or w.startswith("<") or w in {"!", "?"}
            or _is_emoji(w) or "_" in w]


if __name__ == "__main__":
    demo = "@united I can't believe my flight was Cancelled Flightled AGAIN!!! #worstairline :( http://t.co/x"
    print("raw      :", demo)
    print("classical:", clean_classical(demo))
    print("neural   :", clean_neural(demo))
