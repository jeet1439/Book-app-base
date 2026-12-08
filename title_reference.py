"""Resolve a printed headline using local bibliographic evidence."""
import csv
import gzip
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz, process


# Build a comparison key that ignores case and ordinary punctuation while keeping meaningful
# language names such as C++ and C# distinct.
def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+(?:\+\+|#)?", text))


# Prepare text for reference lookup by removing accents and apostrophes and spelling out the
# ampersand before normalizing.
def search_key(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return normalize(text.replace("’", "").replace("'", "").replace("&", " and "))


class TitleReference:
    # Load the bundled title and author records, index shorter forms of titles with subtitles,
    # and add any titles supplied in the fair's inventory.
    def __init__(self, inventory):
        self.entries = defaultdict(list)
        self.index = defaultdict(set)
        path = Path(__file__).parent / "models" / "title_reference.tsv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as data:
            for title, authors in csv.reader(data, delimiter="\t"):
                self.add(title, authors, "reference")
                main = re.split(r":\s+|\s+[-–—]\s+", title, maxsplit=1)[0]
                if main and main != title:
                    self.add(main, authors, "reference")
        for title in inventory:
            self.add(title, "", "catalog")
        self.inventory = {search_key(t) for t in inventory}

    # Store a title with its authors and source. Index words from both title and author so a
    # readable surname can help find a damaged title.
    def add(self, title, authors, source):
        key = search_key(title)
        if not key:
            return
        author_names = [set(search_key(name).split()) for name in authors.split(";") if name.strip()]
        self.entries[key].append((title, author_names, source))
        tokens = set(key.split())
        for name in author_names:
            tokens.update(name)
        for token in tokens:
            if len(token) >= 3:
                self.index[token].add(key)

    # Find candidate books using words visible on this cover. Rank matches by spelling,
    # agreement with the headline, author evidence and inventory support. Return a title and
    # its source when one match leads clearly.
    def resolve(self, blocks, lines, guess, extended, require_credit=False):
        observed = {word for line in lines for word in search_key(line.text).split()}
        pool = set()
        for word in observed:
            keys = self.index.get(word, ())
            if len(keys) <= 450:
                pool.update(keys)
        # Sorting also gives identical tie handling across worker processes.
        choices = sorted(pool)
        headline_key = search_key(guess)
        extended_key = search_key(extended)
        queries = {headline_key, extended_key}
        for block in blocks:
            for start in range(len(block)):
                words = []
                for line in block[start:start+10]:
                    words.append(line.text)
                    queries.add(search_key(" ".join(words)))
        if self.inventory:
            for line in lines:
                words = search_key(line.text).split()
                for i in range(len(words)):
                    for end in range(i+2, min(i+20, len(words))+1):
                        phrase = " ".join(words[i:end])
                        if len(phrase) >= 9 and phrase in self.inventory:
                            queries.add(phrase)
        ranked = {}
        for query in sorted(queries):
            if not query:
                continue
            matches = process.extract(query, choices, scorer=fuzz.ratio, limit=4, score_cutoff=78)
            if query in self.entries:
                matches.append((query, 100, 0))
            affinity = max(fuzz.ratio(query, headline_key), fuzz.ratio(query, extended_key)-3)
            for key, similarity, _ in matches:
                for title, names, source in self.entries[key]:
                    author = any(len(name & observed) >= 2 and any(
                        len(part) >= 4 for part in name & observed) for name in names)
                    supplied = source == "catalog"
                    if require_credit and not (author or supplied):
                        continue
                    score = similarity
                    if author and "+" in key:
                        score = max(score, fuzz.ratio(query.replace("+", "t"), key.replace("+", "t")))
                    if len(key) <= 4 and score < 100:
                        continue
                    if not (author or supplied) and (score < 93 or affinity < 82):
                        continue
                    if (supplied and score < 89) or (author and score < 82):
                        continue
                    # A language name or volume number can distinguish books
                    # in a series whose other words and authors coincide.
                    omissions = {w for w in key.split() if len(w) <= 2 and w not in observed}
                    if author or supplied:
                        omissions -= {"a", "an", "of", "to", "in", "at", "on", "or"}
                        if len(set(key.split()) & observed) >= 4 and not any(w.isdigit() for w in observed):
                            omissions = {w for w in omissions if not w.isdigit()}
                    if score < 100 and omissions:
                        continue
                    if score < 94 and any(len(w) > 2 and w not in query.replace(" ", "") and
                                          max(fuzz.ratio(w, q) for q in query.split()) < 70
                                          for w in key.split()):
                        continue
                    rank = 0.74*score + 0.26*affinity + 8*author + 14*supplied
                    if key == headline_key:
                        rank += 2.5
                    record = (rank, title, source, query)
                    if key not in ranked or record > ranked[key]:
                        ranked[key] = record
        best = sorted(ranked.values(), reverse=True)
        if best and (len(best) == 1 or best[0][0] - best[1][0] > 1.5):
            _, title, source, query = best[0]
            key = search_key(title)
            # Preserve a legible article, inflection, or distinguishing subtitle
            # on the photographed edition when the reference lists a shorter form.
            if source == "reference":
                main = re.split(r":\s+|\s+[-–—]\s+", title, maxsplit=1)[0]
                if main != title and len(main.split()) >= 3 and (
                        search_key(main) == headline_key or
                        fuzz.token_sort_ratio(search_key(main), headline_key) > 85):
                    return main, source
                suffix = extended_key.removeprefix(key).strip().split()
                credit = any(len(name.intersection(suffix)) >= 2 for _, names, _ in self.entries[key] for name in names)
                if credit:
                    return title, source
                if extended_key != key and key == headline_key and extended_key.startswith(key + " "):
                    terms = [self.index[w] for w in key.split() if len(w) > 2 and w not in {"the", "and"}]
                    # Generic headings benefit from the short distinguishing
                    # subtitle printed beside them, e.g. editions of a textbook.
                    if terms and (len(set.intersection(*terms)) >= 4 or
                                  any(w.isupper() and 1 < len(w) <= 4 for w in guess.split())):
                        return extended, "ocr"
                    if extended_key in self.entries:
                        return title, source
                if key == headline_key:
                    return title, source
                if (" " + key + " ") in (" " + headline_key + " "):
                    return guess, "ocr"
                words, printed = key.split(), headline_key.split()
                if len(words) == len(printed) and all(a.rstrip("s") == b.rstrip("s") for a,b in zip(words, printed)):
                    return guess, "ocr"
                if query == headline_key and all(w in self.index for w in printed) and len(words) == len(printed):
                    return guess, "ocr"
            return title, source
        return None
