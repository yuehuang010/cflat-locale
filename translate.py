#!/usr/bin/env python3
"""Translate locale/en-pseudo.json via a local LM Studio model.

Usage:
    python3 translate.py --lang ja
    python3 translate.py --lang zh-Hans --model qwen/qwen4-35b-a3b --batch 3

Writes locale/<lang>.json with the same message keys and translated values.
Existing translations in the output file are kept unless --overwrite is given,
so an interrupted run can simply be re-run to fill in the rest.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
LOCALE_DIR = os.path.join(HERE, "locale")
SOURCE = os.path.join(LOCALE_DIR, "en-pseudo.json")

DEFAULT_BASE_URL = os.environ.get("LMSTUDIO_URL", "http://localhost:1234/v1")

# What a brace means is a property of the FORMAT being translated, not of the checker, and
# the two formats this tool feeds disagree about it flatly:
#
# cflat  - the compiler escapes EVERY literal brace by doubling it, so "{{" is one "{" the
#          reader sees and "{{0}}" is the literal text "{0}", not placeholder 0. A bare
#          `\{\d+\}` scan reads that inner {0} as a placeholder, which breaks in both
#          directions: it demands a placeholder the message does not have, and it lets a
#          model that doubled a real placeholder's braces pass a placeholder-only comparison
#          while rendering wrong. So the scan runs left to right with the escapes as their
#          own alternatives, and alternation prefers the earlier branch at each position:
#          "{{0}}" scans as {{ , }} (no placeholder), and "{{{0}}}" - a literal brace around
#          a real placeholder - as {{ , {0} , }}.
#
# vscode - @vscode/l10n substitutes with /{([^}]+)}/g and leaves any group it has no argument
#          for exactly as it found it. There is NO escape: "{{0}}" is not a literal "{0}",
#          it is the text "{{0}}" with "{{0}" offered to the arg lookup. Two consequences.
#          Doubling must never be required or rewritten, and a span like "{ptr,len}" is a
#          placeholder as far as the runtime is concerned - so it is required to survive
#          verbatim, which is what we want of it anyway.
#
# Set the dialect once at startup with set_dialect(); every helper below reads the globals it
# rebinds. Use the helpers rather than TOKEN_RE directly.
DIALECTS = {
    "cflat": {
        "token": r"\{\{|\}\}|\{\d+\}",
        "escapes": ("{{", "}}"),
        # Substituted into the prompt AFTER .format(), so braces here are written singly.
        "braces": 'NEVER double the braces: write {0}, never {{0}}. Where the English has '
                  'doubled braces, e.g. a "{{ptr,len}} value", keep them doubled exactly as '
                  'given, and never write a lone { or } of your own - every literal brace in '
                  'this corpus is doubled.',
        "braces_review": 'A doubled brace is an escaped literal brace: "{{ptr,len}}" is the '
                         'text "{ptr,len}" the reader sees, not a placeholder. It must stay '
                         'doubled in "tr"; do not report it as a defect and do not "fix" it '
                         'to a single brace. A lone { or } in "tr" that the English does not '
                         'have IS a defect - every literal brace is doubled.',
    },
    "vscode": {
        "token": r"\{[^}]+\}",
        "escapes": (),
        "braces": 'NEVER double the braces and never add or remove one: this format has no '
                  'escape, so {{0}} is not a way of writing {0} - it is broken output. '
                  'Anything in braces, named ({path}) as well as numbered ({0}), is '
                  'substituted at runtime and must be copied through character for '
                  'character. These strings are UI, not prose: $(name) is an icon token, '
                  '**bold** and _italic_ are markdown, and -O0/-O{0} is a compiler flag. '
                  'Copy all of those through exactly, markers included, and translate only '
                  'the words around them.',
        "braces_review": 'This format has no brace escape, so a doubled brace is not an '
                         'escaped literal - "{{0}}" is broken output, not a way of writing '
                         '"{0}". Report "tr" if it doubles, adds or drops a brace the English '
                         'does not have. Anything in braces, named ({path}) as well as '
                         'numbered ({0}), is substituted at runtime and must be copied '
                         'through character for character.',
    },
}
DIALECT = "cflat"
TOKEN_RE = re.compile(DIALECTS[DIALECT]["token"])
BRACE_ESCAPES = DIALECTS[DIALECT]["escapes"]


def set_dialect(name):
    """Choose how braces are read. Call once, before any check runs."""
    global DIALECT, TOKEN_RE, BRACE_ESCAPES
    if name not in DIALECTS:
        raise ValueError("unknown format %r - expected one of %s"
                         % (name, ", ".join(sorted(DIALECTS))))
    DIALECT = name
    TOKEN_RE = re.compile(DIALECTS[name]["token"])
    BRACE_ESCAPES = DIALECTS[name]["escapes"]


def brace_rule(kind="write"):
    """The dialect's brace instruction, for the {braces} slot in every prompt.

    Two audiences need opposite framings of the same fact: a translator is told what to
    write, a reviewer is told what not to report. `kind` picks which.
    """
    return DIALECTS[DIALECT]["braces" if kind == "write" else "braces_review"]


def placeholder_matches(s):
    """Match objects for the real {n} placeholders, skipping doubled-brace escapes."""
    return [m for m in TOKEN_RE.finditer(s) if m.group(0) not in BRACE_ESCAPES]


def placeholder_list(s):
    """The real {n} placeholders in source order, with repeats."""
    return [m.group(0) for m in placeholder_matches(s)]


def has_placeholder(s):
    return bool(placeholder_matches(s))


def sub_placeholders(repl, s):
    """re.sub over the real placeholders only; `repl` takes a match, escapes pass through."""
    return TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(0) in BRACE_ESCAPES else repl(m), s
    )


def split_placeholders(s):
    """The text between the real placeholders, in order - like re.split on {n}."""
    parts, last = [], 0
    for m in placeholder_matches(s):
        parts.append(s[last:m.start()])
        last = m.end()
    parts.append(s[last:])
    return parts


def escape_counts(s):
    """{'{{': 2, '}}': 2} - the doubling is meaningful and must survive translation."""
    return collections.Counter(
        m.group(0) for m in TOKEN_RE.finditer(s) if m.group(0) in BRACE_ESCAPES
    )


def stray_braces(s):
    """Braces that are neither a placeholder nor half of an escape - an unescaped literal.

    Every literal brace arrives doubled, so a lone one in a translation is the model having
    typed a brace of its own (or having dropped one half of a pair). The compiler reads it as
    the start of a placeholder, so it is a formatting error, not cosmetics.
    """
    left = TOKEN_RE.sub("", s)
    return sorted({ch for ch in left if ch in "{}"})

# Literals that must survive translation byte-for-byte. In this corpus single quotes always
# wrap code (keywords, types, flags, calls), never emphasis, so a quoted token that vanishes
# from the output means the model translated something the compiler will print verbatim.
CLI_FLAG_RE = re.compile(r"--[a-z][a-z0-9-]*")
# VS Code renders $(name) as an icon and -O2 is a compiler flag; both are read by machine, so
# a translated "watch" or a localized digit is a broken string rather than a wording choice.
# Harmless on the compiler corpus, which contains neither.
ICON_RE = re.compile(r"\$\([a-z][a-z0-9~-]*\)")
OPT_LEVEL_RE = re.compile(r"-O(?:\{\d+\}|\w+)")
CAMEL_RE = re.compile(r"\b[a-z]+[A-Z][A-Za-z]*\b|\b[A-Z][a-z]+[A-Z][A-Za-z]*\b")
# An opening quote preceded by a letter is a possessive apostrophe ("the interface's slot"),
# not a code span - matching it would pair with the next real quote and swallow whole clauses.
# A closing brace counts too: "{1}'s constructor" is a possessive on a substituted name.
QUOTED_RE = re.compile(r"(?<![A-Za-z0-9}])'([^']+)'")
# A quoted span counts as code if it carries punctuation only code has, or reads as a bare
# lowercase identifier ('move', 'unique', 'auto', 'sink'). Spans holding a {n} placeholder are
# excluded from the verbatim literal check - the placeholder is substituted, so the span cannot
# be required to survive intact - but confusable_diff() still matches them with the placeholder
# wildcarded, because that exemption is otherwise a blind spot.
CODEISH_RE = re.compile(r"[<>()\[\]*._;=+/\\{}]|^[a-z][a-z0-9_]*$")


def quoted_code_spans(s):
    """Quoted spans that read as code, including the ones holding a {n} placeholder."""
    out = []
    for span in QUOTED_RE.findall(s):
        # A code span is short. Anything sentence-length is prose that slipped past the
        # apostrophe guard, and demanding it survive verbatim would be nonsense.
        if len(span) > 40 or span.count(" ") > 4:
            continue
        if CODEISH_RE.search(span) or has_placeholder(span):
            out.append(span)
    return out


def code_literals(s):
    """Every substring of `s` that must appear unchanged in a translation."""
    out = collections.Counter()
    for flag in CLI_FLAG_RE.findall(s):
        out[flag] += 1
    for icon in ICON_RE.findall(s):
        out[icon] += 1
    for opt in OPT_LEVEL_RE.findall(s):
        out[opt] += 1
    for ident in CAMEL_RE.findall(s):
        out[ident] += 1
    for span in quoted_code_spans(s):
        if has_placeholder(span):
            continue
        out["'%s'" % span] += 1
    return out


def literal_diff(english, translated):
    """Report code literals the translation dropped, or repeated the wrong number of times."""
    want = code_literals(english)
    if not want:
        return None
    problems = []
    for literal, n in sorted(want.items()):
        got = translated.count(literal.strip("'") if literal.startswith("'") else literal)
        if got == 0:
            problems.append("dropped %s" % literal)
        elif got < n:
            problems.append("%s x%d->x%d" % (literal, n, got))
    return "; ".join(problems) if problems else None


# Fullwidth forms of ASCII punctuation. In Chinese and Japanese prose these are the CORRECT
# characters - a Chinese sentence uses '，' and '：', and forcing ASCII there reads as broken
# typography. They are only a defect in one place: inside a code literal, where '）' is not a
# parenthesis the compiler or shell will accept. So the check is contextual, not a blanket ban.
FULLWIDTH_TO_ASCII = {chr(c): chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)}
FULLWIDTH_TO_ASCII["　"] = " "  # ideographic space

CJK_RANGES = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
              (0xAC00, 0xD7AF), (0xF900, 0xFAFF))


def _fold_fullwidth(s):
    return "".join(FULLWIDTH_TO_ASCII.get(ch, ch) for ch in s)


def _has_cjk(s):
    return any(any(lo <= ord(ch) <= hi for lo, hi in CJK_RANGES) for ch in s)


def confusable_diff(english, translated):
    """Fullwidth punctuation that has leaked somewhere it will be read as code.

    Two failure modes, both invisible to every other check:

    1. Inside a code literal. `'alignas(0, {1})'` becoming `'alignas（0， {1}）'` still has the
       right placeholder count, the right length and fluent prose around it - and quoted spans
       carrying a placeholder are deliberately exempt from the verbatim literal check, because
       the placeholder is substituted at runtime. That exemption is exactly the hole the
       corruption hides in, so those spans are matched here with the placeholder wildcarded.
    2. In a locale that is not CJK at all. French has no business containing '，'; if one
       appears the model has drifted scripts mid-message.
    """
    folded = _fold_fullwidth(translated)
    if folded == translated:
        return None  # no fullwidth characters at all - the common case, including all of de/es/fr/ru
    if not _has_cjk(translated):
        stray = sorted({ch for ch in translated if ch in FULLWIDTH_TO_ASCII})
        return "fullwidth %s in a non-CJK translation" % " ".join(stray)

    problems = []
    for literal in sorted(code_literals(english)):
        bare = literal.strip("'") if literal.startswith("'") else literal
        # Absent verbatim but present once fullwidth is folded away == corrupted, not dropped.
        if bare not in translated and bare in folded:
            problems.append("fullwidth punctuation inside %s" % literal)
    for span in quoted_code_spans(english):
        if not has_placeholder(span):
            continue  # covered by the literal loop above
        pattern = ".{1,40}?".join(re.escape(part) for part in split_placeholders(span))
        if not re.search(pattern, translated) and re.search(pattern, folded):
            problems.append("fullwidth punctuation inside '%s'" % span)
    return "; ".join(problems) if problems else None


# Scripts where an ordinary English word sitting in a translated sentence is unmistakably a
# failure. Observed with qwen4-35b-a3b: a rare source word ("pointee", "tie", "dangle") is
# not translated but pasted in - or half-translated into "ポイントee" - and the message still
# passes every placeholder check, because the placeholders are all intact.
NON_LATIN_LANGS = {"ja", "ko", "zh-Hans", "zh-Hant", "ru", "uk", "ar", "hi", "el", "he", "th"}
# Latin tokens a non-Latin locale may keep in prose: language keywords and product names.
CODE_WORDS = frozenset(
    "c cpp cflat clang llvm const constexpr volatile explicit static virtual override final "
    "noexcept template typename using namespace operator nullptr null bool int void char "
    "struct class enum union lambda asan jit abi api msvc gcc sdk cli utf rtti raii sfinae "
    "winrt winmd nuget dll exe pri macos windows xcode protected private public return lvalue rvalue extern sret unique".split())
# Filled in by main() from the locale's existing translations: a word the reviewed corpus
# already uses (twice or more) is a house term, not a leak.
LATIN_OK = set()
TARGET_LANG = None  # set by main(); check_message has no other way to learn the locale
LATIN_WORD_RE = re.compile(r"[A-Za-z]+")


def _prose_words(s):
    """Latin words in `s` outside quoted code, placeholders and doubled-brace literals."""
    s = re.sub(r"\{\{.*?\}\}", " ", s)
    s = sub_placeholders(lambda m: " ", s)
    s = re.sub(r"'[^']*'", " ", s)
    return s


def latin_ok_from(messages):
    """Latin prose words the existing translations already use in at least two messages."""
    counts = {}
    for text in messages.values():
        for w in set(LATIN_WORD_RE.findall(_prose_words(text))):
            counts[w.lower()] = counts.get(w.lower(), 0) + 1
    return {w for w, n in counts.items() if n >= 2}


def script_leak_diff(english, translated, lang):
    """English prose left inside a non-Latin translation, or glued onto a native word."""
    if lang not in NON_LATIN_LANGS:
        return None
    prose = _prose_words(translated)
    en_words = {w.lower() for w in LATIN_WORD_RE.findall(_prose_words(english)) if len(w) >= 3}
    en_stems = {w[:5] for w in en_words if len(w) >= 5}
    # Names (Visual Studio, AddressSanitizer, Command Line Tools) are spelled with a capital in
    # the English prose and are kept as written; only lower-case words can be leaked prose.
    en_names = {w for w in LATIN_WORD_RE.findall(_prose_words(english))
                if w[0].isupper() or any(c.isupper() for c in w[1:])}
    bad = []
    for m in LATIN_WORD_RE.finditer(prose):
        w = m.group()
        lw = w.lower()
        if (len(w) == 1 or (w.isupper() and len(w) > 1) or lw in CODE_WORDS or lw in LATIN_OK
                or w in en_names):
            continue
        before = prose[max(0, m.start() - 1):m.start()]
        after = prose[m.end():m.end() + 1]
        # Part of a flag, identifier or path (--error-on-cpp-reparse, fopen/fclose, a_b.c).
        if before in "-_./\\:<>" and before or after in "-_./\\:<>=" and after or after.isdigit():
            continue
        glued = any(ord(c) > 127 and c.isalpha() for c in before + after)
        # "escaped" leaks from "escape": compare 5-letter stems, so an inflected leak is seen.
        if glued or (len(w) >= 4 and (lw in en_words or (len(w) >= 5 and lw[:5] in en_stems))):
            bad.append(w)
    if bad:
        return "English left in the sentence: %s - translate it or paraphrase" % ", ".join(sorted(set(bad))[:5])
    return None


# Characters that exist in one CJK locale's script and essentially never in another's. A
# Japanese sentence containing 是 or 这 is the model slipping into Chinese mid-clause
# ("また是一時のオブジェクト"), which no placeholder check can see.
_ZH_ONLY = re.compile("[这个们为无对请与还并没说吗呢]|是(?!非)")
# Forms that exist only in one Chinese script. A Traditional locale holding 仅/评/次数 (found by
# the cross-model review, not by any check) is the model writing half the sentence in the
# other script. Deliberately excludes characters valid in both (函, 于, 后).
_SIMP_ONLY = re.compile("[仅评数个们这为无对请与还说传参类时针间变据构过递调约误错现实编译释义级总标应该处进从显确认开关]")
_TRAD_ONLY = re.compile("[們這為無對請與還說個傳參類時針間變據構過遞調約誤錯現實編譯釋義級總標應該處進從顯確認開關]")
_KANA = re.compile("[\u3040-\u30ff]")
_HANGUL = re.compile("[\uac00-\ud7af\u1100-\u11ff]")


def wrong_script_diff(translated, lang):
    prose = re.sub(r"'[^']*'", " ", translated)
    if lang == "ja":
        bad = _ZH_ONLY.findall(prose) + _HANGUL.findall(prose)
    elif lang == "zh-Hans":
        bad = _KANA.findall(prose) + _HANGUL.findall(prose) + _TRAD_ONLY.findall(prose)
    elif lang == "zh-Hant":
        bad = _KANA.findall(prose) + _HANGUL.findall(prose) + _SIMP_ONLY.findall(prose)
    elif lang == "ko":
        bad = _KANA.findall(prose)
    else:
        return None
    if bad:
        return "characters from another language's script: %s" % "".join(sorted(set(bad))[:6])
    return None


def _to_katakana(m):
    return chr(ord(m.group(1)) + 0x60)


PAYLOAD_KEY_QUOTED_RE = re.compile("^t\\s*[\"'\u201c\u201d]\\s*[:\uff1a]\\s*[\"'\u201c\u201d]?")
PAYLOAD_KEY_BARE_RE = re.compile("^t\\s*[:\uff1a,]\\s*")
HIRAGANA_BEFORE_PROLONGED_RE = re.compile("([\u3041-\u3096])(?=ー[\u30a1-\u30fa])")


LATIN_LANGS = {"fr", "de", "it", "es", "pt", "pt-BR", "nl", "pl", "tr", "vi"}
# Words that exist in English and in none of the Romance or Germanic targets above.
EN_FUNCTION_WORDS = frozenset(
    "the and is are cannot must with into which this that not instead because".split())


def english_residue_diff(translated, lang, same_language=False):
    """Two or more English function words in a Latin-script translation: the model replied in
    English (wholly, or after a translated opening clause)."""
    if same_language or lang not in LATIN_LANGS:
        return None
    hits = {w.lower() for w in LATIN_WORD_RE.findall(_prose_words(translated))
            if w.lower() in EN_FUNCTION_WORDS}
    if len(hits) >= 2:
        return "reads as English: %s" % ", ".join(sorted(hits))
    return None


_CJK_RUN = "\u3040-\u30ff\u3400-\u9fff"
CJK_SPACE_RE = re.compile("(?<=[%s]) +(?=[%s])" % (_CJK_RUN, _CJK_RUN))


def tidy_translation(text, language):
    """Deterministic fixes for habits the model has but the corpus does not.

    Japanese and Chinese do not put spaces between characters; qwen4 writes "に ムーブできません"
    and "コピー コンストラクタ" often enough that asking in the prompt is not sufficient.
    """
    if isinstance(text, str):
        # The request is {"0": {"t": "<english>"}}; qwen4 sometimes starts its reply from the
        # "t" key: t":"Les opérandes..., t：'??' ..., t':'Операнды... Nothing legitimate starts
        # like that, and no placeholder check can see it.
        stripped = PAYLOAD_KEY_QUOTED_RE.sub("", text, count=1)
        if stripped != text:
            text = stripped[:-1] if stripped.endswith('"') else stripped
        else:
            text = PAYLOAD_KEY_BARE_RE.sub("", text, count=1)
    if isinstance(text, str) and language in ("Japanese", "Simplified Chinese", "Traditional Chinese"):
        text = CJK_SPACE_RE.sub("", text)
    if isinstance(text, str) and language == "Japanese":
        # むーブ -> ムーブ: a hiragana letter in front of a prolonged-sound mark and a katakana
        # letter is a katakana word with one letter written in the wrong syllabary.
        text = HIRAGANA_BEFORE_PROLONGED_RE.sub(_to_katakana, text)
    return text


def render(text, args):
    """The string the user actually sees: {n} substituted, doubled braces collapsed.

    Unescaping is part of rendering, not a separate step - "{{ptr,len}}" prints as
    "{ptr,len}", and the same pass has to do both so a literal brace next to a placeholder
    ("{{{0}}}") is not re-scanned into something else afterwards.
    """
    def one(m):
        tok = m.group(0)
        if tok in BRACE_ESCAPES:
            return tok[0]
        name = tok[1:-1]
        if not name.isdigit():
            return tok  # a named {path} placeholder - samples are positional, so leave it
        i = int(name)
        return args[i] if i < len(args) else tok
    return TOKEN_RE.sub(one, text)


QUOTE_OPENERS = "'\"“‘«「『`"
QUOTE_CLOSERS = "'\"”’»」』`"


def quote_pair_diff(english, translated):
    """A placeholder quoted in the source must not end up with only one of its quotes.

    The rendered check compares literals WITHOUT their quotes, since a locale may quote with
    '', "", or fullwidth pairs - so a half-dropped quote is invisible to it, and French
    shipped `de '{3} :` for `of '{3}':`. Counting quote characters cannot work either: in
    French the apostrophe is a letter (l'allocation, D'ELEMENT), so a balance count is noise.

    Looking only at the two characters adjacent to each placeholder sidesteps both problems.
    Quote STYLE is not enforced, and dropping both quotes is allowed - only the asymmetric
    case is a defect. The elision guard is deliberately restricted to the ASCII apostrophe:
    it exists for French l'{0}, and str.isalpha() is true for Han characters, so applying it
    to fullwidth quotes flags the perfectly correct Chinese "{0}".
    """
    problems = set()
    for m in placeholder_matches(english):
        if not m.start() or m.end() >= len(english):
            continue
        if english[m.start() - 1] not in QUOTE_OPENERS or english[m.end()] not in QUOTE_CLOSERS:
            continue
        for t in placeholder_matches(translated):
            if t.group(0) != m.group(0):
                continue
            before = translated[t.start() - 1] if t.start() else ""
            after = translated[t.end()] if t.end() < len(translated) else ""
            # Latin letters only (ord < 0x250): kana and Han are alpha too, and a Japanese
            # sentence that writes ...が'{1}' with no space is a quote, not an elision.
            elision = (before == "'" and t.start() >= 2
                       and translated[t.start() - 2].isalpha()
                       and ord(translated[t.start() - 2]) < 0x250)
            # `before`/`after` are "" at the string edges, and "" is a substring of every
            # string - so the truthiness test is load-bearing, not defensive.
            opened = bool(before) and before in QUOTE_OPENERS and not elision
            closed = bool(after) and after in QUOTE_CLOSERS
            if opened != closed:
                problems.add("%s is quoted on only one side" % m.group(0))
    return "; ".join(sorted(problems)) if problems else None


def rendered_diff(english, translated, args):
    """Validate the string a user actually sees, not the template.

    Every other check runs on the template, where a quoted span holding a placeholder is
    exempt from the verbatim literal check - the placeholder is substituted at runtime, so
    the span cannot be required to survive intact. Once sample arguments are available that
    exemption is no longer necessary: '{0}<...>' becomes 'Vec<...>' in both the English and
    the translation, and can be compared like any other literal. This is the only check that
    sees inside those spans.

    Literals are compared WITHOUT their surrounding quotes, because a locale may legitimately
    quote with '', "" or fullwidth quotes; it is the code that must survive, not the quoting.
    """
    if not args:
        return None
    ren_en = render(english, args)
    ren_tr = render(translated, args)
    problems = []
    for literal in sorted(code_literals(ren_en)):
        bare = literal.strip("'") if literal.startswith("'") else literal
        if len(bare) < 2:
            continue
        if bare not in ren_tr:
            problems.append("after substitution, dropped %s" % literal)
    # Substitution artefacts: a value that arrives already quoted inside a quoted slot.
    for artefact in ("''", '""'):
        if ren_tr.count(artefact) > ren_en.count(artefact):
            problems.append("substitution produced %s" % artefact)
    return "; ".join(problems) if problems else None


def repetition_diff(translated, min_unit=3, max_unit=48, threshold=4):
    """Catch degenerate repetition - the model looping on a phrase until it runs out of room.

    Observed live: 'no method of {0}.{1} matches the given arguments{2}' produced a correct
    translation followed by the same clause repeated ~60 times. Other checks do notice the
    wreckage, but they describe it misleadingly - the placeholder check reports '{2} x1->x60',
    which reads like a placeholder bug rather than a decoding failure - so the loop gets its
    own diagnosis. It is checked on the tail, since that is where the loop always is.
    """
    s = translated.rstrip()
    for unit in range(min_unit, min(max_unit, len(s) // threshold) + 1):
        tail = s[-unit:]
        if not tail.strip():
            continue
        n = 1
        while s.endswith(tail * (n + 1)):
            n += 1
        if n >= threshold:
            return "repeated %r x%d (decoding loop)" % (tail, n)
    return None


def length_ratio_diff(english, translated, low=0.30, high=4.0):
    """Catch truncation and runaway output.

    A translation that is a third the length of the English almost always means a dropped
    trailing clause - these messages carry a diagnosis AND a remedy, and the remedy is what
    goes missing. Ratios are checked in characters, with CJK given a wider floor since those
    scripts are genuinely far more compact.
    """
    if not english.strip():
        return None
    cjk = sum(1 for ch in translated if "　" <= ch <= "鿿")
    floor = 0.18 if cjk > len(translated) * 0.2 else low
    ratio = len(translated) / len(english)
    if ratio < floor:
        return "suspiciously short: %.2fx English (possible dropped clause)" % ratio
    if ratio > high:
        return "suspiciously long: %.2fx English" % ratio
    return None


# Characters that occupy no visible space. A diagnostic is read by a human to decide what to
# fix, so anything invisible is at best noise and at worst an attack: bidi overrides (U+202A-E,
# U+2066-9) reorder how a line DISPLAYS without changing its bytes, which is the Trojan Source
# trick, and zero-width joiners can hide text entirely. None of it has any business in a
# compiler message, so it is rejected outright rather than warned about.
INVISIBLE_CATEGORIES = {
    "Cf",  # format: zero-width space/joiner, BOM, bidi overrides
    "Cs",  # surrogates
    "Co",  # private use
    "Cn",  # unassigned
    "Zl",  # line separator
    "Zp",  # paragraph separator
}
# Newline is real content here: the source uses it 4 times and translations must preserve it.
ALLOWED_CONTROLS = {"\n"}


def hidden_char_diff(english, translated):
    """Reject invisible characters, and require newline count to match the source."""
    problems = []
    seen = collections.Counter()
    for ch in translated:
        category = unicodedata.category(ch)
        if ch in ALLOWED_CONTROLS:
            continue
        if category in INVISIBLE_CATEGORIES or category == "Cc":
            seen[ch] += 1
        elif category == "Zs" and ch != " ":
            # Occupies space but is not a plain space: NBSP and friends survive copy-paste
            # into code and confuse tooling, so surface them without failing the build.
            seen[ch] += 1

    for ch, count in sorted(seen.items()):
        name = unicodedata.name(ch, "unnamed")
        problems.append("U+%04X %s x%d" % (ord(ch), name, count))

    want_nl, got_nl = english.count("\n"), translated.count("\n")
    if want_nl != got_nl:
        problems.append("newline count %d -> %d" % (want_nl, got_nl))

    return "; ".join(problems) if problems else None


# Terms where picking the wrong word inverts the diagnostic rather than merely reading oddly.
# Only these are hard-enforced; the rest of the glossary is a consistency signal.
STRICT_TERMS = {"heap", "stack"}


def source_digest(english):
    """Fingerprint of the exact English a translation was made from."""
    return hashlib.sha1(english.encode("utf-8")).hexdigest()[:16]


def plan_update(src_messages, existing, digests=None):
    """Work out what an incremental run has to do. en-pseudo.json is the source of truth.

    The key is the identity of a message - it is what the compiler looks a string up by, and
    it is derived from the English, so an edit normally yields a new key and retires the old
    one. Present in the source means current, absent means retired.

    That is *nearly* the whole answer, and the gap is what `digests` closes. The key is built
    from the English with punctuation normalized away, so an edit that only moves punctuation
    keeps its key: changing `Use {3}` to `Use '{3}'` produced 0 new and 0 retired keys, every
    locale reused prose written for the old wording, and nothing anywhere reported a problem.
    The two locales added later translated the new text, so the corpus silently disagreed
    with itself. Comparing the source text against the digest recorded when each translation
    was made catches that without needing the key to change, and without depending on how the
    compiler derives keys - which lives in another repo and can be normalized differently
    again tomorrow.

    A key with no recorded digest is left alone rather than retranslated: absent means "made
    before this was tracked", not "changed". Those are backfilled after the run, so the drift
    is only invisible once.

    Returns (new, removed, changed, unchanged) lists of keys.
    """
    digests = digests or {}
    new = [key for key in src_messages if key not in existing]
    changed = [
        key for key in src_messages
        if key in existing and key in digests
        and digests[key] != source_digest(src_messages[key])
    ]
    stale = set(changed)
    unchanged = [key for key in src_messages if key in existing and key not in stale]
    removed = [key for key in existing if key not in src_messages]
    return new, removed, changed, unchanged


def load_glossary(lang, directory=None):
    """Load locale/glossary/<lang>.json if it exists, else None."""
    path = os.path.join(directory or os.path.join(LOCALE_DIR, "glossary"), "%s.json" % lang)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _mask_longer(text, term, all_terms):
    """Blank out longer glossary terms that contain `term`, so a substring can be counted.

    This is not a corner case: the panel locked heap='堆' and stack='堆疊' for zh-Hant, and
    caller='呼叫者' inside callee='被呼叫者'. Searching for the short term naively finds it
    inside the long one, so "heap is present" would be satisfied by the word for "stack" -
    silently inverting the exact check this glossary exists to make.
    """
    for other in sorted(all_terms, key=len, reverse=True):
        if other != term and term in other:
            text = text.replace(other, "\x00" * len(other))
    return text


def term_present(text, want):
    """Is the glossary term `want` present, allowing for inflection?

    Exact substring matching silently assumes the target language does not decline its nouns.
    Russian does: the panel locked heap='куча', and a correct translation says 'в куче' (the
    prepositional case). Exact matching rejected it as a hard error and dropped the message,
    so the check was failing precisely the language it was needed for.

    Each word of the term is therefore matched by its stem plus a short variable ending, which
    also handles multi-word terms whose FIRST word inflects ('область видимости' appearing as
    'области видимости'). CJK is matched exactly - those scripts do not inflect, and trimming
    a character there changes the word rather than its case.
    """
    if want in text:
        return True
    if _has_cjk(want):
        return False  # exact is correct for CJK; a stem would be a different word
    parts = []
    for word in want.split():
        if len(word) >= 5:
            stem = word[:-2]
        elif len(word) >= 4:
            stem = word[:-1]
        else:
            stem = word  # too short to trim without inviting false matches
        parts.append(re.escape(stem) + r"\w{0,3}")
    return re.search(r"\s+".join(parts), text, re.I) is not None


def glossary_diff(english, translated, glossary):
    """Check that locked terms are rendered correctly and their opposites do not appear.

    Only fires when the English actually contains the term as a whole word, and stays quiet
    when the English mentions both halves of an opposed pair (those messages legitimately
    contain both target terms).
    """
    if not glossary:
        return None
    locked = glossary.get("locked") or {}
    forbidden = glossary.get("forbidden") or {}
    if not locked:
        return None

    # A term only counts when it appears in PROSE. Quoted code ('move'), CLI flags
    # (--heap-audit) and identifiers (HeapAudit) are literals that must survive untranslated,
    # so demanding a target-language rendering for them is exactly backwards.
    prose = QUOTED_RE.sub(" ", english)
    prose = CLI_FLAG_RE.sub(" ", prose)
    prose = CAMEL_RE.sub(" ", prose)

    # Enforcing the exact term is only safe where a wrong word inverts the meaning. Elsewhere
    # ordinary synonyms abound ('呼叫端' vs '呼叫者' for caller are both correct), and treating
    # those as errors would reject good translations and churn the repair loop forever.
    strict = set(glossary.get("strict") or STRICT_TERMS)

    # In a same-language locale (en rewrites English as plain English) a term that
    # renders as itself is NOT a tautology: the failure mode there is a rewrite that drops
    # "heap" or paraphrases it into "stack", which is exactly what this check catches. Skip
    # the identity case only when the locale is actually a different language.
    same_language = bool(glossary.get("same_language"))

    vocabulary = {info["term"] for info in locked.values()}
    problems = []
    for term, info in sorted(locked.items()):
        # English inflects too, and 'if the callee only borrows' is as much a use of borrow
        # as 'a borrow of storage' is. Matching the bare word missed those messages entirely,
        # so a locale could leave the term untranslated there and no check would say so - the
        # same \w{0,3} tolerance term_consistency_diff already uses on this side.
        if not re.search(r"\b%s\w{0,3}\b" % re.escape(term), prose, re.I):
            continue
        want = info["term"]
        # An English word that is itself the accepted rendering (e.g. 'lambda' kept as-is)
        # gives no signal, so skip it rather than assert on a tautology.
        if want.lower() == term.lower() and not same_language:
            continue

        severity = "error" if term in strict else "warn"
        # Stemming handles regular inflection, but not a stem that changes shape: German
        # leihen becomes geliehen in the passive, and no prefix of 'leihen' matches that.
        # A locked entry may therefore list extra accepted forms, so the check tests the
        # rendering rather than the spelling of one principal part.
        accepted = [want] + list(info.get("variants") or [])
        if not any(term_present(_mask_longer(translated, w, vocabulary), w) for w in accepted):
            problems.append((severity, "'%s' should render as '%s'" % (term, want)))

        for bad in forbidden.get(term, []):
            # If the English mentions the opposite too, both terms belong in the output and
            # only the positive check above can tell them apart.
            opposite = next((o for o, i in locked.items() if i["term"] == bad), None)
            if opposite and re.search(r"\b%s\b" % re.escape(opposite), prose, re.I):
                continue
            if bad in _mask_longer(translated, bad, vocabulary):
                problems.append(
                    (severity, "'%s' rendered with '%s', which means '%s'" % (term, bad, opposite or bad))
                )

    return problems or None


# Words that end a sentence without starting a new one, so a following lowercase letter is
# correct rather than a missing capital.
ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "cf", "approx"}


def _prose_only(text):
    """Strip the spans a style check must not read: quoted code, flags, identifiers.

    'borrow' as a quoted keyword is the language's own spelling and has to survive; the word
    borrow in a sentence is jargon this locale is meant to have removed. Only the second is a
    finding, and the difference between them is exactly this substitution.
    """
    text = QUOTED_RE.sub(" ", text)
    text = CLI_FLAG_RE.sub(" ", text)
    return CAMEL_RE.sub(" ", text)


def avoid_diff(translated, glossary):
    """Jargon the locale set out to remove, still present in the finished prose.

    Driven by the glossary's "avoid" map ({term: plain wording}) rather than a list in the
    code, for the same reason the locked terms live there: which words a locale refuses is a
    property of that locale, and belongs in the file a human reviews. Warnings only - the
    message is understandable, just not simple, and dropping it would be a worse outcome than
    shipping it. The repair loop feeds these back with the suggested wording attached.
    """
    if not glossary:
        return None
    avoid = glossary.get("avoid") or {}
    if not avoid:
        return None
    prose = _prose_only(translated)
    problems = []
    for term, plain in sorted(avoid.items()):
        if re.search(r"\b%s\b" % re.escape(term), prose, re.I):
            problems.append("'%s' is jargon here%s" % (term, " - say %s" % plain if plain else ""))
    return "; ".join(problems) if problems else None


# A term used this many times or fewer has not established a habit, and a term echoed in more
# than this share of its uses is the locale's settled choice rather than an outlier. Both are
# calibrated against the corpus below, not guessed.
CONSISTENCY_MIN_USES = 4
CONSISTENCY_MINORITY = 0.25


def term_consistency_diff(src_messages, tr_messages, glossary):
    """One message keeping an English term the rest of the locale translates.

    Every other check reads one message at a time, and that is exactly why the German
    regression survived: `BORROWS`/`Callee` is not wrong in any way a single message reveals.
    Keeping a term in English is legitimate - ja keeps `sink`, es keeps `heap` - so there is
    no rule that reads one string and knows. What makes it a defect is disagreement with the
    same locale's other 146 messages, and that is visible without reading the language.

    This covers the case the glossary cannot: a term the panel left `unresolved` is enforced
    by nothing at all, and `callee` and `borrow` are both unresolved in de with an empty
    `avoid` map, so the rewrite that put English into German passed CLEAN and was re-scored
    4.00. The reviewer's own note said 'leiht' would be more idiomatic - above the flag
    threshold, so the score gate let it through. See LESSONS.md section 1.

    Warnings, never errors. The evidence is statistical: a term genuinely split between two
    renderings is a style wobble, not a broken build, and the repair loop is the right place
    to settle it.

    Measured over the whole corpus (9 translated locales x 147 messages): 3 findings, all
    genuine - the de regression, ja leaving `callee` English mid-Japanese, es leaving
    `pointee`. No false positives. Same-language locales are excluded, where English terms
    are the expected output and the glossary's `avoid` map is the check that applies; leaving
    them in added 3 findings, all of them noise.
    """
    if not glossary or glossary.get("same_language"):
        return []
    terms = set(glossary.get("locked") or {}) | set(glossary.get("unresolved") or {})
    issues = []
    for term in sorted(terms):
        pattern = re.compile(r"\b%s\w{0,3}\b" % re.escape(term), re.I)
        used = [k for k, en in src_messages.items()
                if k in tr_messages and pattern.search(_prose_only(en))]
        if len(used) <= CONSISTENCY_MIN_USES:
            continue
        echoed = [k for k in used if pattern.search(_prose_only(tr_messages[k]))]
        if not echoed or len(echoed) > len(used) * CONSISTENCY_MINORITY:
            continue
        for key in echoed:
            issues.append({
                "key": key,
                "kind": "inconsistent",
                "severity": "warn",
                "detail": "'%s' is left in English here but translated in %d of %d uses"
                          % (term, len(used) - len(echoed), len(used)),
            })
    return issues


def sentence_case_diff(translated):
    """A second sentence that starts in lower case.

    A diagnostic starts lowercase by convention, and the rewrite prompt says so - which the
    model over-applied to every sentence after the first once it started splitting long
    clauses into short ones. Only meaningful where the locale's capitalization rules are
    English, so the caller gates this on a same-language glossary.
    """
    # Quoted code stands in as a word that is capitalized but ends lowercase, because it has
    # to behave correctly on BOTH sides of a full stop. It is often the last thing before one
    # ("... is declared '{2}'. writing through ..."), which a non-word marker would hide - and
    # just as often the first thing after one ("... declares it '{5}'. '{6}' is part of the
    # promise ..."), which is correct English that a lowercase marker reports as a missing
    # capital. Capitalizing a code span would corrupt the code, so it can never be the finding.
    prose = QUOTED_RE.sub("Code", translated)
    bad = []
    for m in re.finditer(r"(\S*[a-z0-9])\.\s+([a-z]\w*)", prose):
        word = m.group(1).lower()
        if word in ABBREVIATIONS or len(word) == 1 or "." in word:
            continue  # "e.g. {1}" and "a. b" end no sentence
        # Report the offending WORD, not the span: the text searched has had quoted code
        # substituted out, so a span quoted from it would name text the file does not contain.
        bad.append("'%s'" % m.group(2))
    return "sentence starts lower case: %s" % ", ".join(bad) if bad else None


def quoted_placeholders(s):
    """{"'{0}'", ...} - the real placeholders that carry an ASCII single quote on both sides."""
    return {"'%s'" % m.group(0) for m in placeholder_matches(s)
            if s[m.start() - 1:m.start()] == "'" and s[m.end():m.end() + 1] == "'"}


def stray_quote_diff(english, translated):
    """Quotes invented around a placeholder the English left bare.

    Single quotes mean CODE in this corpus, so adding them changes what the message claims:
    '{3}' tells the reader to type {3} literally. The rendered check cannot see it - the
    substituted text is identical either way apart from the quotes it is comparing without.
    """
    added = sorted(quoted_placeholders(translated) - quoted_placeholders(english))
    if not added:
        return None
    # Only a finding when the English really did leave that placeholder bare somewhere.
    quoted_en = quoted_placeholders(english)
    bare = {p for p in placeholder_list(english) if "'%s'" % p not in quoted_en}
    added = [q for q in added if q.strip("'") in bare]
    return "quotes added around %s" % " ".join(added) if added else None


def check_message(english, translated, strict_literals=True, glossary=None, args=None):
    """Full validation for one message. Returns [(severity, code, detail), ...].

    'error' means do not write this translation; 'warn' means write it but surface it.
    Every check here is language-agnostic on purpose - it must work for a locale nobody
    on the team can read, which is the whole point of adding a new language.
    """
    problems = []
    if not isinstance(translated, str) or not translated.strip():
        return [("error", "empty", "no translation")]

    # Checked before placeholders: a decoding loop trips several checks at once, and this is
    # the one that names the actual cause.
    loop = repetition_diff(translated)
    if loop:
        problems.append(("error", "repetition", loop))

    diff = placeholder_diff(english, translated)
    if diff:
        problems.append(("error", "placeholder", diff))

    lit = literal_diff(english, translated)
    if lit:
        problems.append(("error" if strict_literals else "warn", "literal", lit))

    ren = rendered_diff(english, translated, args)
    if ren:
        problems.append(("error" if strict_literals else "warn", "rendered", ren))

    quo = quote_pair_diff(english, translated)
    if quo:
        problems.append(("error" if strict_literals else "warn", "quotes", quo))

    conf = confusable_diff(english, translated)
    if conf:
        problems.append(("error" if strict_literals else "warn", "confusable", conf))

    hidden = hidden_char_diff(english, translated)
    if hidden:
        problems.append(("error", "hidden", hidden))

    wrong = wrong_script_diff(translated, TARGET_LANG or (glossary or {}).get("locale"))
    if wrong:
        problems.append(("error", "wrongscript", wrong))

    leak = script_leak_diff(english, translated, TARGET_LANG or (glossary or {}).get("locale"))
    if leak:
        problems.append(("error", "leak", leak))

    for severity, detail in glossary_diff(english, translated, glossary) or []:
        problems.append((severity, "glossary", detail))

    jargon = avoid_diff(translated, glossary)
    if jargon:
        problems.append(("warn", "jargon", jargon))

    # Style checks that assume English capitalization and English quoting conventions. They
    # are correct only for a locale that rewrites English as English; asserting them on a
    # translation would fail locales that legitimately quote or capitalize differently.
    if (glossary or {}).get("same_language"):
        case = sentence_case_diff(translated)
        if case:
            problems.append(("warn", "sentencecase", case))
        stray = stray_quote_diff(english, translated)
        if stray:
            problems.append(("warn", "strayquote", stray))

    if translated.strip() == english.strip() and sub_placeholders(lambda m: "", english).strip():
        # Only the same-language locale (plain English) may legitimately repeat the source.
        # Everywhere else a verbatim copy is the model giving up - qwen4 did exactly that for
        # two German messages, and as a warning it shipped.
        prose_words = LATIN_WORD_RE.findall(_prose_words(english))
        fatal = not (glossary or {}).get("same_language") and len(prose_words) >= 4
        problems.append(("error" if fatal else "warn", "untranslated", "identical to English"))

    residue = english_residue_diff(translated, TARGET_LANG or (glossary or {}).get("locale"),
                                   bool((glossary or {}).get("same_language")))
    if residue:
        problems.append(("error", "english", residue))

    length = length_ratio_diff(english, translated)
    if length:
        problems.append(("warn", "length", length))

    return problems


def errors_of(problems):
    return [p for p in problems if p[0] == "error"]


def describe(problems):
    return "; ".join("%s: %s" % (code, detail) for _, code, detail in problems)

# Friendly names help the model far more than bare codes.
LANG_NAMES = {
    "ar": "Arabic",
    "de": "German",
    # Not a language: a register. en restates the English diagnostics in the plain
    # English of a student who writes cflat but does not write compilers. See SIMPLIFY_LANGS.
    "en": "Simple English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "pt-BR": "Brazilian Portuguese",
    "ru": "Russian",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh-Hans": "Simplified Chinese",
    "zh-Hant": "Traditional Chinese",
}

# Bump when the wording below changes: it is recorded in the output so a file can be tied to
# the prompt that produced it, and a stale file can be spotted without re-reading every string.
PROMPT_VERSION = 4

SYSTEM_PROMPT = """You are a professional software localizer translating compiler \
diagnostic messages for a C-like programming language toolchain into {language}.

Rules:
1. Translate ONLY the natural-language prose.
2. Keep every placeholder ({{0}}, {{1}}, {{2}}, ...) exactly as-is, same count, same \
spelling. Reorder them only if the target grammar requires it. {braces}
3. Anything inside single quotes is CODE. Copy it through character for character, \
including any English words inside it. '(function<...>)value' stays '(function<...>)value' \
- do NOT translate 'value' there. Same for 'auto', 'return;', 'move', 'unique', 'sink', \
'new T[n]', '.copy()', 'alignas', '--asan', 'clang_rt.asan_dynamic', and type syntax like \
'{{0}}<...>'. If a quoted token appears twice, it must appear twice in your output.
4. These words are opposites in this domain and mistranslating one inverts the meaning. \
Be exact:
   - "caller" = the code making the call; "callee" = the function being called.
   - "heap" = dynamic allocation ('new'); "stack" = automatic/local storage. NEVER render \
"heap" with the word for "stack".
   - "borrow" = temporary access without ownership; "own"/"take ownership" = responsible \
for freeing; "move" = transfer of ownership.
   - "sink" = a parameter that consumes/absorbs a value. It is NOT a bus, a drain, or a \
basin - use the established programming term in {language}, or keep the English word.
   - "decay" = the implicit array-to-pointer type conversion. It is NOT rot or decomposition.
   - "pointee" = the object a pointer points at.
5. Translate the WHOLE message. Each one states a problem AND a remedy; dropping the \
trailing advice makes it useless.
6. Keep the register terse and technical, like a compiler error message. Preserve the \
punctuation and capitalization conventions of the target language.
7. Use one consistent term per concept across all messages - do not vary the rendering of \
"borrow", "own", "slot", "scope" from one string to the next.
8. Never leave an ordinary English word standing in the middle of a translated sentence, \
and never glue a Latin fragment onto a native word. If you do not know the established term, \
paraphrase in {language}. Only quoted code, placeholders and language keywords (const, \
explicit, struct, class, enum, nullptr, bool) stay in English. Hard words in this domain:
   - "tie" (overloads) = two candidates match equally well, so the call is ambiguous.
   - "dangle" / "dangling" = a pointer left pointing at memory that was already freed.
   - "escape" (of 'this' or a reference) = outlive the object it points into.
   - "leak" = allocated memory that is never freed.
   - "bind" (a reference) = attach a reference to a value; "bitfield" = a struct member \
that occupies a fixed number of bits.
9. Start at the FIRST word. The opening clause names the problem and is as mandatory as the \
closing advice; a reply that begins halfway through the English is a failure.

You will receive a compact JSON object mapping numeric ids to objects with:
  "t" - the English string to translate
  "a" - example values for its placeholders, where a[0] is a sample {{0}}, a[1] a sample \
{{1}}, and so on. These show you what each placeholder actually holds at runtime, so you can \
tell whether {{0}} is a type, a variable, a function or a whole phrase, and choose the right \
grammar, article, gender and word order around it.

  "c" - notes the author wrote for translators, saying where the string appears or what a \
placeholder holds. Read them; they are the only thing that disambiguates a short string.

The examples and notes are CONTEXT ONLY. Never copy an example value or a note into your \
translation and never substitute one for a placeholder - the output must still contain \
{{0}}, {{1}}, ... exactly as the English does. Some entries may have no "a" or "c"; \
translate those the same way.

Some entries are REVISIONS of an earlier attempt and carry:
  "prev" - the previous translation, which a reviewer judged inadequate
  "why"  - the reviewer's objection
  "hint" - the reviewer's suggested wording, which may itself be wrong
Treat "why" as the thing to fix and "hint" as one option, not an instruction: the reviewer \
did not see these rules and its suggestion may break a placeholder or translate a code \
literal. Produce your own best translation obeying every rule above. If you judge "prev" was \
already correct, return it unchanged.

Reply with ONLY a compact JSON object mapping the SAME ids to the translated strings. No \
markdown fences, no commentary, no reasoning. /no_think"""

# Locales that rewrite English into another register of English rather than translating it.
# Everything downstream (validation, review, glossary) is unchanged; only the two prompts
# differ, because "is this a faithful translation" is the wrong question to ask about them.
SIMPLIFY_LANGS = {"en"}

# Versioned separately from PROMPT_VERSION: revising the rewrite rules says nothing about the
# translation prompt, and bumping the shared number would mark seven untouched locales stale.
SIMPLIFY_PROMPT_VERSION = 3

SIMPLIFY_SYSTEM_PROMPT = """You are rewriting compiler diagnostic messages for a C-like \
programming language toolchain into SIMPLE ENGLISH.

The reader is a high-school or undergraduate student who writes programs in this language \
but has never written a compiler or a library. They know variables, functions, types, \
arrays, pointers, the stack and the heap. They do NOT know compiler jargon, standards \
wording, or library-author vocabulary.

Your output is still an English compiler message. Rewrite it; do not explain it, do not \
address the reader as "you should note that", and do not add a tutorial.

Rules:
1. Rewrite ONLY the natural-language prose.
2. Keep every placeholder ({{0}}, {{1}}, {{2}}, ...) exactly as-is, same count, same \
spelling. Reorder them only if the new sentence needs it. {braces}
3. Anything inside single quotes is CODE. Copy it through character for character. \
'(function<...>)value' stays '(function<...>)value' - do NOT reword 'value' there. Same for \
'auto', 'return;', 'move', 'unique', 'sink', 'new T[n]', '.copy()', 'alignas', '--asan', \
'clang_rt.asan_dynamic', and type syntax like '{{0}}<...>'. If a quoted token appears twice, \
it must appear twice in your output. Never invent new quoted code, and never add quotes \
around a placeholder the English left bare: if the English says "({{3}} it in the body)", \
write {{3}} unquoted there too.
4. Use common words and ordinary spoken grammar. Short sentences. Active voice. Say "you" \
for the programmer and "the compiler" for the tool. Prefer:
   - "cannot" over "is ill-formed" / "is not permitted"
   - "make a copy of" over "copy-construct"
   - "the value is destroyed when the block ends" over "the object is destroyed at scope exit"
   - "the compiler works out the type for you" over "the type is deduced"
   - "must line up in memory at" over "requires an alignment of"
   Split a long sentence into two short ones instead of stacking clauses with dashes and \
semicolons.
5. KEEP these words - they are the terms the reader already knows and the terms our \
documentation uses: heap, stack, pointer, function, parameter, argument, type, array, \
variable, scope, copy, move, allocate, free. Never swap "heap" and "stack": "heap" is \
memory you get with 'new', "stack" is the local variables in the current block.
6. REPLACE this jargon with plain wording, keeping the meaning exact:
   - "callee" -> "the function you are calling"; "caller" -> "the calling code" (or "where \
the call is made")
   - "sink parameter" -> "a parameter that takes over the value"
   - "takes ownership" -> "takes over the value and frees it later"
   - "borrows" -> "only uses it, and does not free it"
   - "decay" -> "an array turns into a pointer"
   - "pointee" -> "the value the pointer points at"
   - "by-value parameter" -> "a parameter that takes a copy". Reword it; do not simply \
delete the words, or the message stops saying what kind of parameter it is.
   - "dereference" -> "read through the pointer" (keep the '*' code as written)
   - "lvalue"/"rvalue"/"ill-formed"/"instantiate"/"elide"/"well-defined" -> plain wording
   - "is undefined" / "undefined behavior" -> say what the student sees: "is not safe and \
can crash or corrupt memory". Rewrite the whole clause so it reads as English; never write \
"causes anything to happen".
   - "contract" (of a method or interface) -> "the promise the interface makes"
   - "slot" -> "position" / "field"
   - "variadic" -> "takes any number of arguments"
   - "non-capturing lambda" -> "a lambda that does not use any outside variables"
   - "converts to" -> "can be used as"
7. Rewrite the WHOLE message. Each one states a problem AND how to fix it; dropping the \
trailing fix makes it useless. Keep it about the same length or shorter - simple does not \
mean longer.
8. Keep the terse register of a compiler message: no greetings, no apologies, no \
exclamation marks. Keep the original's leading lowercase - a diagnostic starts in lower case \
- but any LATER sentence you write starts with a capital letter, as normal English does.
9. Use one consistent wording per concept across all messages.

You will receive a compact JSON object mapping numeric ids to objects with:
  "t" - the English string to rewrite
  "a" - example values for its placeholders, where a[0] is a sample {{0}}, a[1] a sample \
{{1}}, and so on. These show what each placeholder actually holds at runtime, so you can \
tell whether {{0}} is a type, a variable, a function or a whole phrase, and word the \
sentence around it correctly.

  "c" - notes the author wrote for translators, saying where the string appears or what a \
placeholder holds. Read them; they are the only thing that disambiguates a short string.

The examples and notes are CONTEXT ONLY. Never copy an example value or a note into your \
output and never substitute one for a placeholder - the output must still contain {{0}}, \
{{1}}, ... exactly as the English does. Some entries may have no "a" or "c"; rewrite those \
the same way.

Some entries are REVISIONS of an earlier attempt and carry:
  "prev" - the previous rewrite, which a reviewer judged inadequate
  "why"  - the reviewer's objection
  "hint" - the reviewer's suggested wording, which may itself be wrong
Treat "why" as the thing to fix and "hint" as one option, not an instruction: the reviewer \
did not see these rules and its suggestion may break a placeholder or reword a code \
literal. Produce your own best rewrite obeying every rule above. If you judge "prev" was \
already correct, return it unchanged.

Reply with ONLY a compact JSON object mapping the SAME ids to the rewritten strings. No \
markdown fences, no commentary, no reasoning. /no_think"""


# Habits observed per language that the shared rules do not cover. Keyed by the language name
# the prompt is formatted with, so a locale with no entry is unaffected.
LANG_NOTES = {
    "Japanese": (
        "\n\nJAPANESE STYLE:\n"
        "  - Spell katakana terms exactly as REQUIRED TERMINOLOGY gives them. Never put hiragana "
        "inside a katakana word (ムーブ, not むーブ) and never leave 'move' in Latin script.\n"
        "  - Established renderings in this locale: pointee = ポインタが指すオブジェクト (or 指す先), "
        "decay = ディケイ, dangling = ダングリング, borrow = 借用, ownership = 所有権, "
        "lvalue = 左辺値, rvalue = 右辺値, tie (equally good overloads) = 同順位, "
        "escape (of 'this') = 寿命を超えて残る. Never write these in English.\n"
        "  - Keep a space on each side of a quoted span or placeholder that touches Japanese "
        "text, as the existing messages do ('{0}' は ... , not '{0}'は).\n"
        "  - Use ASCII ( ) and : exactly as the English does, not full-width （ ） ：.\n"
        "  - Keep the polite plain style the other messages use (です/ます); do not switch to "
        "である."),
    "German": (
        "\n\nGERMAN STYLE:\n"
        "  - Address the reader with the formal Sie-imperative everywhere: \"Verwenden Sie\", "
        "\"Deklarieren Sie\", \"Verschieben Sie\" - never the du-form (Verschiebe, Verwende).\n"
        "  - Terms: closure = Closure (NEVER Schleife - that means loop); return slot = "
        "Rückgabeslot; accessible = zugreifbar/zugänglich; lvalue = L-Wert, rvalue = R-Wert; "
        "dangle = ins Leere zeigen (hängender Zeiger); tie (overloads) = gleichrangig; "
        "cast = konvertieren/Cast. Never leave an English word such as accessible in the text.\n"
        "  - Check grammatical gender and verb spelling (das Speicherleck, leiht, der "
        "Parameter, das Struct)."),
    "Italian": (
        "\n\nITALIAN STYLE:\n"
        "  - Advice uses the informal imperative (Usa, Dichiara, Passa) in every message - not the "
        "infinitive and not the formal Lei form.\n"
        "  - Translate \"pointee\" as \"l'oggetto puntato\" and \"dangling\" as \"pendente\"; "
        "do not leave either in English."),
    "Spanish": (
        "\n\nSPANISH STYLE:\n"
        "  - Advice uses the formal usted imperative (Use, Declare, Pase) in every message."),
    "Korean": (
        "\n\nKOREAN STYLE:\n"
        "  - Descriptions end in -합니다/-습니다; the advice that follows ends in -하세요 "
        "(never -하십시오), as the existing messages do.\n"
        "  - Keep lvalue and rvalue in Latin script. Write const as const and \"non-const\" as "
        "\"const가 아닌\" - do not invent 비상수 or 좌값.\n"
        "  - Use the particle forms -을(를) / -이(가) / -은(는) after a placeholder."),
    "Simplified Chinese": (
        "\n\nCHINESE STYLE:\n"
        "  - Use full-width ， ； ： （ ） in running text, as the existing messages do, but "
        "keep quoted code and placeholders exactly as written.\n"
        "  - Never mix in Japanese kana or Traditional-only characters."),
    "Traditional Chinese": (
        "\n\nCHINESE STYLE:\n"
        "  - Use full-width ， ； ： （ ） in running text, as the existing messages do, but "
        "keep quoted code and placeholders exactly as written.\n"
        "  - Write Traditional characters and Taiwan usage (e.g. 程式, 函式, 參數, 指標), never "
        "Simplified forms or Mainland terms."),
}


def lang_notes(language):
    return LANG_NOTES.get(language, "")


def system_prompt_for(lang):
    """The prompt template for a locale: translate, or rewrite in the same language."""
    return SIMPLIFY_SYSTEM_PROMPT if lang in SIMPLIFY_LANGS else SYSTEM_PROMPT


def compact(obj):
    """Smallest faithful JSON encoding - no indent, no spaces after separators."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class Stats:
    """Rolling throughput counters for a run."""

    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.requests = 0
        self.failures = 0
        self.items = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.request_seconds = 0.0

    def add_request(self, usage, elapsed):
        with self.lock:
            self.requests += 1
            self.request_seconds += elapsed
            if usage:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                details = usage.get("completion_tokens_details") or {}
                self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)

    def bump(self, field, n=1):
        with self.lock:
            setattr(self, field, getattr(self, field) + n)

    @property
    def wall(self):
        return max(time.time() - self.t0, 1e-9)

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    def summary(self, label="throughput"):
        w = self.wall
        lines = [
            "--- %s ---" % label,
            "wall time:        %.1fs" % w,
            "requests:         %d ok, %d failed (%.1fs avg)"
            % (
                self.requests,
                self.failures,
                self.request_seconds / self.requests if self.requests else 0.0,
            ),
            "messages:         %d  (%.2f msg/s, %.1f ms/msg)"
            % (self.items, self.items / w, 1000.0 * w / self.items if self.items else 0.0),
            "tokens:           %d prompt + %d completion = %d"
            % (self.prompt_tokens, self.completion_tokens, self.total_tokens),
            "reasoning tokens: %d (%.0f%% of completion - should be 0)"
            % (
                self.reasoning_tokens,
                100.0 * self.reasoning_tokens / self.completion_tokens if self.completion_tokens else 0.0,
            ),
            "generation:       %.1f completion tok/s (%.1f total tok/s)"
            % (self.completion_tokens / w, self.total_tokens / w),
        ]
        if self.items:
            lines.append("cost per message: %.1f prompt + %.1f completion tokens"
                         % (self.prompt_tokens / self.items, self.completion_tokens / self.items))
        return "\n".join(lines)


# Verified against LM Studio 1234 with qwen/qwen3.6-27b: "reasoning_effort":"none" is the
# only knob that actually suppresses the thinking block (256 completion tokens -> 6 on a
# trivial prompt). "reasoning":{"enabled":false}, "chat_template_kwargs":{"thinking":false}
# and reasoning_effort "low" are all accepted but ignored. enable_thinking is kept because
# some other Qwen3 builds do honour it, and unknown keys are ignored rather than rejected.
REASONING_EFFORT = "none"


# This LM Studio build rejects response_format {"type":"json_object"} outright - it accepts
# only "json_schema" or "text". Sending json_object costs a 400 plus a full retry on every
# request, so the schema form is used instead: it is both accepted and stricter.
def json_schema_format(name="reply", value_schema=None, ids=None):
    """Schema for {id: <value>} replies. Defaults to string values (translation shape).

    Callers wanting a different value shape MUST pass value_schema - a mismatched schema
    does not fail loudly, it yields replies that parse but get discarded downstream.

    Pass `ids` - the ids this batch actually sent - to require every one of them. Without it
    the schema is an open object, and an open object is satisfied by ONE property: the
    grammar lets the model close the brace after the first entry, and with short strings it
    does exactly that. A batch of 8 VS Code UI strings came back as {"0": "..."} and the
    other seven were re-sent one request at a time. Naming the ids costs nothing and makes
    the short reply ungrammatical rather than merely disappointing.
    """
    value = value_schema or {"type": "string"}
    if ids is None:
        schema = {"type": "object", "additionalProperties": value}
    else:
        ids = [str(i) for i in ids]
        schema = {
            "type": "object",
            "properties": {i: value for i in ids},
            "required": ids,
            "additionalProperties": False,
        }
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def chat(base_url, model, messages, temperature, timeout, retries=3, json_mode=True, stats=None,
         reasoning_effort=REASONING_EFFORT, seed=None, response_format=None, max_tokens=None):
    """One chat completion. Thinking disabled, compact payload, JSON mode when supported.

    Returns the reply text; token usage and timing are folded into `stats` if given.

    `max_tokens` is not optional in practice. Without it a degenerate repetition loop runs
    until the per-slot context is exhausted - at context 119552 across 4 slots that is ~30k
    tokens burned on a reply that was garbage after the first 200. The cap converts a
    multi-minute stall into a fast, obvious failure.
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if seed is not None:
        payload["seed"] = seed
    if json_mode:
        payload["response_format"] = response_format or json_schema_format()

    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=compact(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            if stats is not None:
                stats.add_request(body.get("usage"), time.time() - started)
            return content
        except urllib.error.HTTPError as exc:
            last_err = exc
            # Some models reject json_object or the reasoning knobs; retry plainly.
            if payload.pop("response_format", None) is not None:
                continue
            if payload.pop("reasoning_effort", None) is not None:
                payload.pop("chat_template_kwargs", None)
                continue
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError("LM Studio request failed after %d attempts: %s" % (retries, last_err))


def extract_json_object(text):
    """Pull the first top-level JSON object out of a model reply."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text.strip())
    # Strip <think>...</think> style reasoning blocks some models emit.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in reply")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object in reply")


def placeholders(s):
    """All placeholders in order-independent form, preserving multiplicity."""
    return sorted(placeholder_list(s))


def placeholder_counts(s):
    """{'{0}': 2, '{1}': 1} - identity AND number of occurrences."""
    return collections.Counter(placeholder_list(s))


def placeholder_diff(english, translated):
    """Return a human-readable reason the placeholders differ, or None if they match.

    Checks each thing independently so the message says which one broke: total count, the
    set of distinct placeholders, per-placeholder multiplicity, the doubling of literal
    braces, and any brace left unescaped.
    """
    want, got = placeholder_counts(english), placeholder_counts(translated)
    want_esc, got_esc = escape_counts(english), escape_counts(translated)
    # A lone brace in the English means a source string that predates the escaping, so the
    # translation cannot be held to a rule its own source breaks.
    strays = stray_braces(translated) if not stray_braces(english) else []
    if want == got and want_esc == got_esc and not strays:
        return None
    parts = []
    if strays:
        parts.append("unescaped brace %s (write it doubled)" % " ".join(strays))
    if want_esc != got_esc:
        parts.append(
            "brace escaping %s -> %s"
            % (dict(want_esc) or "none", dict(got_esc) or "none")
        )
    if sum(want.values()) != sum(got.values()):
        parts.append("count %d -> %d" % (sum(want.values()), sum(got.values())))
    missing = sorted(set(want) - set(got))
    added = sorted(set(got) - set(want))
    if missing:
        parts.append("dropped %s" % ",".join(missing))
    if added:
        parts.append("invented %s" % ",".join(added))
    repeated = sorted(p for p in set(want) & set(got) if want[p] != got[p])
    if repeated:
        parts.append(
            "multiplicity %s" % ",".join("%s x%d->x%d" % (p, want[p], got[p]) for p in repeated)
        )
    return "; ".join(parts)


def glossary_prompt(glossary):
    """Render locked terms as an instruction block, so the model is told the answer up front."""
    if not glossary or not glossary.get("locked"):
        return ""
    same_language = bool(glossary.get("same_language"))
    lines = ["", "REQUIRED TERMINOLOGY - use exactly these renderings:"]
    for term, info in sorted(glossary["locked"].items()):
        identity = info["term"].lower() == term.lower()
        if identity and not same_language:
            continue
        # In a same-language locale the instruction is to KEEP the word, which is a real
        # instruction rather than the tautology it would be for a translation.
        line = ('  keep the word "%s"' % term) if identity else ('  "%s" -> %s' % (term, info["term"]))
        opposites = glossary.get("forbidden", {}).get(term)
        if opposites:
            line += "   (never %s - that means something else)" % ", ".join(opposites)
        lines.append(line)
    return "\n".join(lines)


def max_tokens_for(batch_size):
    """A generous ceiling on a translation reply, sized from measured usage.

    Measured on this corpus: a 6-message batch completes in ~258 tokens and a 12-message
    batch in ~481. The cap below leaves roughly 4x headroom, so it never truncates real
    output - its only job is to stop a decoding loop early instead of letting it run to the
    per-slot context limit.
    """
    return 512 + 192 * max(1, batch_size)


def translate_batch(items, language, base_url, model, temperature, timeout, json_mode=True, stats=None,
                    reasoning_effort=REASONING_EFFORT, seed=None, glossary=None, max_tokens=None,
                    examples=None, comments=None, feedback=None, system_prompt=None):
    """items: list of (key, english). Returns dict key -> translation.

    The real message keys are ~60 chars of hashed slug each and carry no meaning for
    the model, so they are swapped for tiny numeric ids over the wire and mapped back
    here. Payload is compact JSON: no indentation, no spaces after separators.

    `comments` maps a key to the notes the string's author left for translators - the
    VS Code l10n formats carry them inline, and for a three-word UI string they are often the
    only thing that says which sense of the word is meant.

    `examples` maps a key to sample values for its placeholders. A placeholder is opaque on
    its own - '{0}' could be a type, a variable or a whole clause, and languages that inflect
    around a noun need to know which. Passing a sample lets the model choose the right
    grammar. They are sent as data beside the string, never substituted into it.
    """
    ids = {str(n): key for n, (key, _) in enumerate(items)}
    payload = {}
    for n, (key, english) in enumerate(items):
        entry = {"t": english}
        sample = (examples or {}).get(key)
        if sample:
            entry["a"] = sample
        note_c = (comments or {}).get(key)
        if note_c:
            entry["c"] = note_c
        note = (feedback or {}).get(key)
        if note:
            if note.get("prior"):
                entry["prev"] = note["prior"]
            if note.get("note"):
                entry["why"] = note["note"]
            if note.get("suggestion"):
                entry["hint"] = note["suggestion"]
        payload[str(n)] = entry
    reply = chat(
        base_url,
        model,
        [
            {
                "role": "system",
                "content": (system_prompt or SYSTEM_PROMPT).format(
                    language=language, braces=brace_rule())
                + glossary_prompt(glossary) + lang_notes(language),
            },
            {"role": "user", "content": compact(payload)},
        ],
        temperature,
        timeout,
        json_mode=json_mode,
        stats=stats,
        reasoning_effort=reasoning_effort,
        # Require exactly the ids this batch sent: an open schema lets the model stop after
        # one entry, and with short UI strings it does.
        response_format=json_schema_format(ids=ids),
        seed=seed,
        max_tokens=max_tokens or max_tokens_for(len(items)),
    )
    out = extract_json_object(reply)
    if not isinstance(out, dict):
        raise ValueError("reply was not a JSON object")
    got = {}
    for n, v in out.items():
        if n not in ids:
            # Observed: qwen returned the id "0" as ".0" on a single-item repair batch. The
            # whole reply was otherwise correct, but the key mismatch dropped the message and
            # reported it as "empty: no translation", which points at the wrong problem.
            # Recover the id when the key is only decorated - never when it names another id.
            stripped = re.sub(r"\D", "", n)
            if stripped in ids and stripped not in out:
                n = stripped
            else:
                continue
        got[ids[n]] = tidy_translation(v, language)
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, help="target locale code, e.g. ja, fr, zh-Hans")
    ap.add_argument("--language-name", help="override the human-readable language name sent to the model")
    ap.add_argument("--model", default="qwen/qwen4-35b-a3b", help="LM Studio model id")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--out", help="output path (default <out-dir>/<lang>.json)")
    ap.add_argument("--out-dir", default=LOCALE_DIR, help="directory for the translated file")
    ap.add_argument("--glossary-dir", help="directory of locked glossaries (default locale/glossary)")
    ap.add_argument("--no-glossary", action="store_true", help="ignore any locked glossary")
    ap.add_argument("--batch", type=int, default=6, help="messages per request")
    ap.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="in-flight requests (LM Studio batches up to its parallel-slot count; measured 4)",
    )
    # Greedy decoding plus a fixed seed is the closest this stack gets to a repeatable run.
    # It is not a guarantee: batched inference reorders floating-point reductions depending
    # on what else is in flight, so identical inputs can still differ. That is exactly why
    # correctness is enforced by check_message() rather than by hoping for a stable sample.
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42, help="sampling seed; --seed -1 to omit")
    ap.add_argument("--retry-attempts", type=int, default=3,
                    help="resampled single-message retries before a message is dropped")
    ap.add_argument("--feedback",
                    help="JSON {key: {note, suggestion, prior}} from a review; those messages "
                         "are re-translated with the objection supplied as context")
    ap.add_argument("--no-examples", action="store_true",
                    help="ignore argumentExamples even when the source provides them")
    ap.add_argument(
        "--allow-literal-drift",
        action="store_true",
        help="downgrade quoted-code/identifier loss from an error to a warning",
    )
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--limit", type=int, help="only translate the first N untranslated messages")
    ap.add_argument("--overwrite", action="store_true", help="retranslate keys already present in the output")
    ap.add_argument(
        "--keep-removed",
        action="store_true",
        help="keep translations whose key is no longer in the source (default: drop them)",
    )
    ap.add_argument(
        "--no-json-mode",
        action="store_true",
        help="do not request response_format=json_object (auto-falls back anyway)",
    )
    ap.add_argument(
        "--reasoning-effort",
        default=REASONING_EFFORT,
        help="'none' disables the thinking block (default); pass '' to leave the model's default",
    )
    args = ap.parse_args()

    language = args.language_name or LANG_NAMES.get(args.lang, args.lang)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = args.out or os.path.join(args.out_dir, "%s.json" % args.lang)
    glossary = None if args.no_glossary else load_glossary(args.lang, args.glossary_dir)

    with open(args.source, encoding="utf-8") as f:
        src = json.load(f)
    src_messages = src["messages"]
    # Optional: sample placeholder values, keyed exactly like messages. Absent in older
    # sources, so everything downstream treats them as a bonus rather than a requirement.
    examples = src.get("argumentExamples") or {}
    if args.no_examples:
        examples = {}
    # The source doc says which format it came from; a VS Code bundle reads braces the
    # opposite way round from the compiler, and the adapter records that as "format".
    set_dialect(src.get("format") or "cflat")
    comments = src.get("comments") or {}

    feedback = {}
    if args.feedback:
        with open(args.feedback, encoding="utf-8") as f:
            feedback = json.load(f)
        feedback = {k: v for k, v in feedback.items() if k in src_messages}

    existing = {}
    if os.path.exists(out_path) and not args.overwrite:
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f).get("messages", {})
    LATIN_OK.update(latin_ok_from(existing))
    # A glossary term locked to its own English spelling is a house term, not a leak.
    for info in ((glossary or {}).get("locked") or {}).values():
        LATIN_OK.update(w.lower() for w in LATIN_WORD_RE.findall(info.get("term", "")))
    global TARGET_LANG
    TARGET_LANG = args.lang

    build_path = os.path.splitext(out_path)[0] + ".build.json"

    # Incremental plan against the source of truth. Retired keys are dropped up front so a
    # stale translation of a message that no longer exists cannot survive in the output.
    new_keys, removed_keys, changed_keys, unchanged = plan_update(
        src_messages, existing, load_source_digests(out_path))
    if removed_keys and not args.keep_removed:
        for key in removed_keys:
            existing.pop(key, None)

    # A message with reviewer feedback is re-translated even though it is already present:
    # the point of the pass is to improve it, not to fill a gap. A message whose English moved
    # under a stable key is redone for a blunter reason - what is on disk translates text the
    # source no longer contains.
    new_set = set(new_keys) | set(changed_keys) | set(feedback)
    todo = [(k, src_messages[k]) for k in src_messages if k in new_set]
    if args.limit:
        todo = todo[: args.limit]

    print("source:   %s (%d messages)" % (args.source, len(src_messages)))
    print("target:   %s -> %s%s" % (
        args.lang, language, " (rewrite, not translation)" if args.lang in SIMPLIFY_LANGS else ""))
    print("model:    %s @ %s" % (args.model, args.base_url))
    if glossary:
        print("glossary: %d locked term(s)" % len(glossary.get("locked") or {}))
    print(
        "plan:     %d new, %d retired, %d edited in place, %d unchanged (reused)"
        % (len(new_keys), len(removed_keys), len(changed_keys), len(unchanged))
    )
    if changed_keys:
        print("          English changed under a stable key: %s%s" % (
            ", ".join(k[:34] for k in changed_keys[:3]),
            " ..." if len(changed_keys) > 3 else "",
        ))
    if removed_keys:
        print("          retired keys %s: %s%s" % (
            "dropped" if not args.keep_removed else "kept (--keep-removed)",
            ", ".join(k[:34] for k in removed_keys[:3]),
            " ..." if len(removed_keys) > 3 else "",
        ))
    print("to do:    %d (%d reused from previous run)" % (len(todo), len(existing)))

    result = dict(existing)
    warnings = []
    rejected = []
    stats = Stats()
    state_lock = threading.Lock()
    batches = [todo[i : i + args.batch] for i in range(0, len(todo), args.batch)]

    def call(items, attempt=0, retry_note=None):
        # Retries change the BATCH SIZE, not the sampling. Measured: all 12 messages a batch
        # could not produce succeed at seed 42 / temp 0.0 when asked for alone, so isolation
        # is the whole effect and greedy decoding - the highest-quality setting available - is
        # worth keeping. An earlier version raised temperature on later attempts; the run that
        # fixed zh-Hans never reached attempt 2, so that was unexercised speculation and is
        # gone. Only the seed moves, which cannot cost quality if the first try already failed.
        # (A fixed seed is reproducible only on an idle server anyway: under concurrent
        # batching the batch composition perturbs the logits.)
        seed = None if args.seed < 0 else args.seed + max(0, attempt - 1) * 1009
        temperature = args.temperature
        # From the second isolated retry, let the model think. Measured on qwen4-35b-a3b: the
        # messages it fails greedily (a bare "JA", an invented {0}, a pasted '"t":"' prefix)
        # succeed at reasoning_effort "low" for 1-2s each, and only the few that already
        # failed twice pay for it.
        thinking = attempt >= 2 and args.reasoning_effort == REASONING_EFFORT
        return translate_batch(
            items,
            language,
            args.base_url,
            args.model,
            temperature,
            args.timeout,
            json_mode=not args.no_json_mode,
            stats=stats,
            reasoning_effort="low" if thinking else args.reasoning_effort,
            seed=seed,
            glossary=glossary,
            max_tokens=4000 if thinking else max_tokens_for(len(items)),
            examples=examples,
            comments=comments,
            feedback=dict(feedback, **retry_note) if retry_note else feedback,
            system_prompt=system_prompt_for(args.lang),
        )

    def run_batch(index_and_batch):
        i, batch = index_and_batch
        try:
            got = call(batch)
        except Exception as exc:  # noqa: BLE001 - keep going on the rest of the file
            # A batch reply is one JSON object, so ONE bad message takes the whole batch with
            # it: a decoding loop in message 3 truncates the object and every message in the
            # batch parses as nothing. Abandoning all six here was silent and permanent - the
            # per-message retry below never ran, because it only handles messages that parsed
            # and then failed validation. Worse, a repair round re-forms the identical batch
            # and fails identically, so the messages could never be recovered. Falling back to
            # one request per message isolates the offender and rescues its innocent
            # neighbours, which is almost always five of the six.
            stats.bump("failures")
            with state_lock:
                warnings.append("batch at %d failed: %s - falling back to single messages"
                                % (i, exc))
            print("  !! batch at %d failed: %s - retrying %d message(s) singly"
                  % (i, exc, len(batch)), file=sys.stderr)
            got = {}
            for n, (key, english) in enumerate(batch):
                for attempt in range(1, args.retry_attempts + 1):
                    try:
                        got.update(call([(key, english)], attempt))
                        break
                    except Exception as inner:  # noqa: BLE001
                        stats.bump("failures")
                        if attempt == args.retry_attempts:
                            with state_lock:
                                warnings.append("%s: single retry failed: %s" % (key, inner))
            if not got:
                return

        accepted = {}
        for key, english in batch:
            translated = got.get(key)

            # Placeholders and quoted code are load-bearing: a dropped {n} or a translated
            # identifier is a crash or bad advice at runtime. A failing message is retried
            # alone (a single-message prompt is much easier for the model to get right) and
            # dropped if it fails again, rather than written out broken.
            problems = check_message(
                english, translated, not args.allow_literal_drift, glossary,
                examples.get(key),
            )
            if errors_of(problems):
                first = describe(errors_of(problems))
                fixed = False
                # A single-message prompt is much easier for the model to get right, and each
                # attempt resamples differently (see call()), so these are genuinely independent
                # tries rather than the same computation repeated.
                leak_only = None  # a retry whose ONLY error is the English-leak heuristic
                # Retries run greedy (temperature 0), so a bare retry of the same prompt returns
                # the same text: with qwen4 three "retries" produced one identical failure. Tell
                # the model what the validator rejected instead, through the revision channel
                # (prev/why) the prompt already explains.
                failed_text, failed_why = translated, describe(errors_of(problems))
                for attempt in range(1, args.retry_attempts + 1):
                    retried = None
                    note = None
                    if isinstance(failed_text, str) and failed_text.strip():
                        note = {key: {"prior": failed_text, "note":
                                      "automatic checks rejected this translation: %s. Fix exactly "
                                      "that, keep every placeholder, and translate the whole "
                                      "message." % failed_why}}
                    try:
                        retried = call([(key, english)], attempt, note).get(key)
                    except Exception:  # noqa: BLE001
                        stats.bump("failures")
                        continue
                    retry_problems = check_message(
                        english, retried, not args.allow_literal_drift, glossary,
                        examples.get(key),
                    )
                    if retried and errors_of(retry_problems):
                        failed_text, failed_why = retried, describe(errors_of(retry_problems))
                    if retried and {c for _, c, _ in errors_of(retry_problems)} == {"leak"}:
                        leak_only = (retried, retry_problems)
                    if retried and not errors_of(retry_problems):
                        translated = retried
                        problems = retry_problems
                        fixed = True
                        with state_lock:
                            warnings.append("%s: %s on first try, retry %d ok"
                                            % (key, first, attempt))
                        break
                if not fixed and leak_only:
                    # The leak check is a heuristic (a legitimate unquoted term it has not seen
                    # looks the same as a stray English word). Everything load-bearing passed,
                    # so keep the text and surface it for review instead of dropping the message.
                    translated, problems = leak_only
                    problems = [("warn" if c == "leak" else sv, c, d) for sv, c, d in problems]
                    fixed = True
                    with state_lock:
                        warnings.append("%s: kept after %d retries with an English-leak warning"
                                        % (key, args.retry_attempts))
                if not fixed:
                    with state_lock:
                        rejected.append((key, first))
                    print("  !! %s: %s - not written after %d retries"
                          % (key, first, args.retry_attempts), file=sys.stderr)
                    continue

            for _, code, detail in problems:
                with state_lock:
                    warnings.append("%s: %s: %s" % (key, code, detail))
            accepted[key] = translated

        with state_lock:
            result.update(accepted)
            stats.items += len(accepted)
            # Write after each batch so a long run is resumable.
            write_out(out_path, args.lang, src_messages, result)
            done = stats.items
        eta = (len(todo) - done) * stats.wall / done if done else 0.0
        print(
            "  %d/%d  (%.2f msg/s, %.0f tok/s, eta %.0fs)"
            % (done, len(todo), done / stats.wall, stats.completion_tokens / stats.wall, eta),
            flush=True,
        )

    if args.concurrency > 1:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(run_batch, enumerate(batches)))
    else:
        for item in enumerate(batches):
            run_batch(item)

    write_out(out_path, args.lang, src_messages, result)
    # Keys this run produced, plus any still unattributed. Recording only the former leaves a
    # file translated before provenance existed almost entirely blank, and an absent entry
    # reads as "nobody wrote this" - which lets the repair loop hand a model back its own
    # prose. Reused keys that already have an author keep it.
    record_provenance(out_path, args.model,
                      [k for k, _ in todo if k in result], result, src_messages)
    record_source_digests(out_path, [k for k, _ in todo if k in result], result, src_messages)
    print("\nwrote %s (%d/%d messages)" % (out_path, len(result), len(src_messages)))

    # Final placeholder audit over everything on disk, including keys carried over from
    # an earlier run - the per-batch check only sees what this run produced.
    bad = [
        (k, describe(errs))
        for k, v in result.items()
        if k in src_messages
        # The English-leak check is a heuristic, so it must not fail a file: legacy messages
        # legitimately keep terms (thunk, simd) that it cannot tell from a stray English word.
        for errs in [[e for e in errors_of(check_message(
            src_messages[k], v, not args.allow_literal_drift, glossary, examples.get(k)))
            if e[1] != "leak"]]
        if errs
    ]
    print(
        "placeholder audit: %d/%d ok, %d rejected this run, %d bad on disk"
        % (len(result) - len(bad), len(result), len(rejected), len(bad))
    )
    for key, diff in bad:
        print("  BAD %s: %s" % (key, diff))

    # Cross-message consistency, which the per-message audit above cannot see. Reported, not
    # rejected: the finding is about the corpus, so dropping one message would not fix it.
    inconsistent = term_consistency_diff(src_messages, result, glossary)
    if inconsistent:
        print("consistency: %d message(s) disagree with the rest of this locale" % len(inconsistent))
        for issue in inconsistent:
            print("  ODD %s: %s" % (issue["key"], issue["detail"]))

    # Provenance sidecar: what produced this file, so a run can be repeated or a stale file
    # spotted. Kept out of the locale JSON itself so consumers see only locale + messages.
    with open(build_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "locale": args.lang,
                "language": language,
                "model": args.model,
                "prompt_version": (
                    SIMPLIFY_PROMPT_VERSION if args.lang in SIMPLIFY_LANGS else PROMPT_VERSION
                ),
                "prompt": "simplify" if args.lang in SIMPLIFY_LANGS else "translate",
                "glossary_locked": sorted((glossary or {}).get("locked", {})),
                "seed": None if args.seed < 0 else args.seed,
                "temperature": args.temperature,
                "reasoning_effort": args.reasoning_effort,
                "batch": args.batch,
                "concurrency": args.concurrency,
                "messages": len(result),
                "incremental": {
                    "new": len(new_keys),
                    "retired": len(removed_keys),
                    "edited_in_place": len(changed_keys),
                    "reused": len(unchanged),
                },
                "retired_keys": removed_keys,
                "edited_in_place_keys": changed_keys,
                "rejected": [{"key": k, "reason": d} for k, d in rejected],
                "validator_errors_on_disk": [{"key": k, "reason": d} for k, d in bad],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")
    print("build info: %s" % build_path)

    print("\n" + stats.summary("translation throughput"))
    if rejected:
        print("\n%d message(s) dropped for placeholder mismatch (re-run to retry):" % len(rejected))
        for key, diff in rejected:
            print("  - %s: %s" % (key, diff))
    if warnings:
        print("\n%d warning(s):" % len(warnings))
        for w in warnings:
            print("  - %s" % w)
    return 1 if (bad or rejected) else 0


def provenance_path(out_path):
    return out_path[:-5] + ".provenance.json" if out_path.endswith(".json") else out_path + ".provenance"


def record_provenance(out_path, model, keys, all_keys, src_messages):
    """Remember which model produced each message.

    The cross-model repair loop has two models writing into one file, and without a record
    the next run cannot tell them apart: the reviewer ends up grading its own earlier rewrite
    (the exact bias the loop exists to remove) and rewrites the same message every run. This
    is per-message and survives across runs, which the in-memory round guard does not.
    """
    path = provenance_path(out_path)
    data = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (ValueError, OSError):
            data = {}
    for k in all_keys:          # backfill: an unattributed key is indistinguishable from
        data.setdefault(k, model)   # unwritten, and the repair loop needs an author for each
    data.update({k: model for k in keys})   # this run's own work always wins
    data = {k: v for k, v in data.items() if k in src_messages}  # drop retired keys
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def source_digest_path(out_path):
    return out_path[:-5] + ".source.json" if out_path.endswith(".json") else out_path + ".source"


def load_source_digests(out_path):
    path = source_digest_path(out_path)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return {}


def record_source_digests(out_path, keys, all_keys, src_messages):
    """Remember which English each message was translated from.

    Backfill semantics match provenance for the same reason: a missing entry means the
    translation predates this record, not that the source changed, so `setdefault` records
    today's English without claiming the message was rechecked. Keys this run produced always
    get today's digest, since they were translated from exactly it.
    """
    path = source_digest_path(out_path)
    data = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (ValueError, OSError):
            data = {}
    for k in all_keys:
        if k in src_messages:
            data.setdefault(k, source_digest(src_messages[k]))
    for k in keys:
        if k in src_messages:
            data[k] = source_digest(src_messages[k])
    data = {k: v for k, v in data.items() if k in src_messages}   # drop retired keys
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def write_out(path, lang, src_messages, translations):
    """Write output preserving the source key order."""
    ordered = {k: translations[k] for k in src_messages if k in translations}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"locale": lang, "messages": ordered}, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
