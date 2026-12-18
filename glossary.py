#!/usr/bin/env python3
"""Locked-terminology glossaries: the term list, the file format, and a validator.

    python3 glossary.py terms                         # what a glossary must decide
    python3 glossary.py check locale/glossary/ja.json  # validate one, with corpus evidence

Glossaries are WRITTEN BY CLAUDE, not polled from local models. Ask Claude to write
locale/glossary/<lang>.json for a new language; it chooses each term from the established
usage in that language's compiler and programming documentation (and, once a translation
exists, from how the corpus already renders it), then runs `check` on the result. A panel of
models agreed with the shipped locales only 34-56% of the time on contested terms (LESSONS
section 16), and it needed three model loads; this needs none.

Every defect found in the first seven locales was a single wrong term, not bad prose:
heap -> stack, sink -> bus, callee -> caller, decay -> rot. Terms are a closed set of ~20 per
language, so unlike 140 free-form messages they can be settled once and then enforced
mechanically forever.

File format (locale/glossary/<lang>.json):

    {
      "locale": "ja",                  # must match the file name
      "language": "Japanese",
      "note": "who wrote it and what evidence it rests on",
      "models": [],                    # kept for compatibility; always empty now
      "locked": {                      # term -> the rendering every message must use
        "heap": {"term": "ヒープ", "agreement": "claude-written", "voters": 0}
      },
      "forbidden": {"heap": ["スタック"], "stack": ["ヒープ"]},   # opposed pairs
      "unresolved": {                  # deliberately NOT enforced, each with a reason
        "decay": {"reason": "no established rendering", "answers": {}}
      }
    }

A term is locked only when the language has one established rendering. If practice varies, or
the English word is what the language actually uses, say so: lock the English word as its own
rendering, or leave the term under "unresolved" with the reason. An unenforced term never
blocks a build; a wrongly locked one fails every message that uses the right word.
"""

import argparse
import json
import os
import re
import sys

from translate import (
    LANG_NAMES,
    LOCALE_DIR,
    SIMPLIFY_LANGS,
    set_dialect,
    term_present,
)

GLOSSARY_DIR = os.path.join(LOCALE_DIR, "glossary")

# The terms worth locking: every one is either a pair whose confusion inverts meaning, or a
# term a model actually got wrong in the first seven locales.
TERMS = [
    "heap", "stack", "caller", "callee", "borrow", "ownership", "move", "sink", "decay",
    "pointee", "closure", "lambda", "scope", "allocation", "pointer", "by-value", "overload",
    "destructor", "alignment", "slot",
]

# Confusing either half of these inverts the meaning of a diagnostic, so once both sides are
# locked each one's term is forbidden in a message that only mentions the other.
OPPOSED_PAIRS = [("heap", "stack"), ("caller", "callee")]

TERM_GLOSS = {
    "heap": "dynamically allocated storage, obtained with 'new'; the opposite of stack",
    "stack": "automatic/local storage released at scope exit; the opposite of heap",
    "caller": "the code that makes a function call",
    "callee": "the function being called",
    "borrow": "temporary access to a value without taking ownership",
    "ownership": "responsibility for releasing a value",
    "move": "transfer of ownership from one place to another",
    "sink": "a parameter that consumes/absorbs a value, taking ownership of it",
    "decay": "the implicit conversion of an array to a pointer",
    "pointee": "the object that a pointer points at",
    "closure": "a callable capturing its environment",
    "lambda": "an anonymous inline function",
    "scope": "the region of code in which a binding is live",
    "allocation": "a block of memory obtained at runtime",
    "pointer": "a value holding an address",
    "by-value": "a parameter passed as a copy rather than a reference",
    "overload": "one of several functions sharing a name but differing in parameters",
    "destructor": "the function run when a value is released",
    "alignment": "the required byte boundary of an allocation",
    "slot": "a storage position in a structure or interface",
}


def cmd_terms(args):
    print("A glossary decides these %d terms. Lock one only if the language has a single "
          "established rendering.\n" % len(TERMS))
    for t in TERMS:
        print("  %-11s %s" % (t, TERM_GLOSS[t]))
    print("\nOpposed pairs (must get DIFFERENT renderings): %s"
          % ", ".join("%s/%s" % p for p in OPPOSED_PAIRS))
    print("\nFile format" + __doc__.split("File format", 1)[1].split("A term is locked", 1)[0].rstrip())
    return 0


def _corpus_evidence(lang, glossary, source_path, locale_dir):
    """For each locked term: how many messages use the English word, and how many of those
    already render it as the locked term. Zero coverage means the term is either wrong or
    simply not exercised yet - the writer has to look, the validator cannot know which."""
    out_path = os.path.join(locale_dir, "%s.json" % lang)
    if not (os.path.exists(source_path) and os.path.exists(out_path)):
        return None
    with open(source_path, encoding="utf-8") as f:
        src = json.load(f)["messages"]
    with open(out_path, encoding="utf-8") as f:
        tr = json.load(f)["messages"]
    rows = []
    for term, info in sorted((glossary.get("locked") or {}).items()):
        if not isinstance(info, dict) or not info.get("term"):
            continue
        word = re.compile(r"\b%s\b" % re.escape(term), re.I)
        used = [k for k, en in src.items() if word.search(re.sub(r"'[^']*'", " ", en)) and k in tr]
        hit = sum(1 for k in used if term_present(tr[k], info["term"]))
        rows.append((term, info["term"], len(used), hit))
    return rows


def cmd_check(args):
    path = args.file
    problems, notes = [], []
    try:
        with open(path, encoding="utf-8") as f:
            g = json.load(f)
    except (OSError, ValueError) as exc:
        print("!! cannot read %s: %s" % (path, exc), file=sys.stderr)
        return 2
    lang = os.path.splitext(os.path.basename(path))[0]

    if g.get("locale") != lang:
        problems.append('"locale" is %r but the file is %s.json' % (g.get("locale"), lang))
    if not g.get("language"):
        problems.append('"language" is missing (expected e.g. %r)' % LANG_NAMES.get(lang, lang))
    if not g.get("note"):
        problems.append('"note" is missing - say who wrote it and what evidence it rests on')

    locked = g.get("locked")
    if not isinstance(locked, dict) or not locked:
        problems.append('"locked" must be a non-empty object')
        locked = {}
    for term, info in list(locked.items()):
        if term not in TERMS:
            notes.append("locked term %r is not in the standard list (fine if intended)" % term)
        if not isinstance(info, dict) or not str(info.get("term", "")).strip():
            problems.append("locked[%r] needs a non-empty \"term\"" % term)
            locked.pop(term)

    unresolved = g.get("unresolved") or {}
    if not isinstance(unresolved, dict):
        problems.append('"unresolved" must be an object of {term: {"reason": ...}}')
        unresolved = {}
    same_language = lang in SIMPLIFY_LANGS
    for term in TERMS:
        if term not in locked and term not in unresolved and not same_language:
            problems.append("%r is neither locked nor listed under \"unresolved\" - decide it" % term)
    for term in set(locked) & set(unresolved):
        problems.append("%r is both locked and unresolved" % term)
    for term, info in unresolved.items():
        if not (isinstance(info, dict) and info.get("reason")):
            problems.append("unresolved[%r] needs a \"reason\"" % term)

    forbidden = g.get("forbidden") or {}
    for a, b in OPPOSED_PAIRS:
        if a in locked and b in locked:
            ta, tb = locked[a]["term"], locked[b]["term"]
            if ta == tb and not same_language:
                problems.append("%s and %s are both %r: the pair exists to tell them apart" % (a, b, ta))
            # Advisory: whether to forbid the opposite term is a judgment (a language that keeps
            # both as English words, or whose terms overlap as substrings, may not be able to).
            if tb not in (forbidden.get(a) or []):
                notes.append("forbidden[%r] does not list %r (the %s term) - add it if safe" % (a, tb, b))
            if ta not in (forbidden.get(b) or []):
                notes.append("forbidden[%r] does not list %r (the %s term) - add it if safe" % (b, ta, a))
        elif not same_language:
            problems.append("%s and %s must both be locked: confusing them inverts the meaning, "
                            "and the check that catches it is off otherwise" % (a, b))

    for term, banned in forbidden.items():
        if term in locked and locked[term]["term"] in (banned or []):
            problems.append("forbidden[%r] contains its own locked term %r" % (term, locked[term]["term"]))

    evidence = _corpus_evidence(lang, g, args.source, args.locale_dir)
    if evidence:
        print("corpus evidence (messages using the English term / of those, already rendered "
              "as the locked term):")
        for term, rendering, used, hit in evidence:
            flag = "   <-- look: used %d times, never rendered this way" % used if used and not hit else ""
            print("  %-11s %-18s %3d / %-3d%s" % (term, rendering, used, hit, flag))
    for n in notes:
        print("note: " + n)
    if problems:
        print("\n%d problem(s) in %s:" % (len(problems), path))
        for p in problems:
            print("  - " + p)
        return 1
    print("\n%s: ok (%d locked, %d unresolved)" % (path, len(locked), len(unresolved)))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("terms", help="print the terms a glossary must decide and the file format")
    c = sub.add_parser("check", help="validate a glossary file")
    c.add_argument("file")
    c.add_argument("--source", default=os.path.join(LOCALE_DIR, "en-pseudo.json"))
    c.add_argument("--locale-dir", default=os.path.join(LOCALE_DIR, "output"),
                   help="translations to measure the locked terms against, if present")
    args = ap.parse_args()
    set_dialect("cflat")
    return {"terms": cmd_terms, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
