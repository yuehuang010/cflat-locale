#!/usr/bin/env python3
"""Build a locked terminology glossary per language by polling several models.

    python3 glossary.py --langs ja,ko,zh-Hans,zh-Hant,fr,de,it,es,ru --out-dir /tmp/panel

NOTE: the glossaries this repo ships are hand-written and this script does NOT produce them
any more. It is kept as a research tool - a way to ask what a panel thinks - and it refuses
to overwrite a hand-written file. Point --out-dir somewhere else and diff.

Every defect found in the first seven locales was a single wrong term, not bad prose:
heap -> stack, sink -> bus, callee -> caller, decay -> rot. Terms are a closed set of
~20 per language, so unlike 140 free-form messages they can be settled once and then
enforced mechanically forever.

Each model is asked independently for the established rendering of each term. Where the
models agree unanimously the term is locked automatically; where they disagree it is
recorded as unresolved and simply not enforced, so a disputed term never blocks a build.

Models are loaded one at a time via the `lms` CLI, so only one ever occupies the GPU. The
languages are asked concurrently while a model is resident, since the swap is the expensive
step, not the request. See LESSONS.md section 16 for why the output is no longer shipped.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from translate import (
    DEFAULT_BASE_URL,
    LANG_NAMES,
    LOCALE_DIR,
    REASONING_EFFORT,
    SIMPLIFY_LANGS,
    Stats,
    chat,
    compact,
    extract_json_object,
    json_schema_format,
)

GLOSSARY_DIR = os.path.join(LOCALE_DIR, "glossary")

# The terms worth locking: every one is either a pair whose confusion inverts meaning, or a
# term a model actually got wrong in the first seven locales.
TERMS = [
    "heap",
    "stack",
    "caller",
    "callee",
    "borrow",
    "ownership",
    "move",
    "sink",
    "decay",
    "pointee",
    "closure",
    "lambda",
    "scope",
    "allocation",
    "pointer",
    "by-value",
    "overload",
    "destructor",
    "alignment",
    "slot",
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

SYSTEM_PROMPT = """You are a terminology expert for programming-language documentation in \
{language}.

For each English term you will give the ESTABLISHED {language} term used in compiler and \
programming documentation - the wording a professional {language} toolchain would print. \
Do not invent or translate literally; report standard usage.

If the established practice is to keep the English word untranslated, return the English \
word itself. Return the bare term only: no explanation, no alternatives, no parentheses.

CRITICAL: "heap" and "stack" are different things and MUST get different terms. Likewise \
"caller" and "callee" are opposites and MUST get different terms.

Reply with ONLY a compact JSON object mapping each English term to its {language} term. \
No markdown fences, no commentary, no reasoning. /no_think"""


def lms(*args):
    """Run an `lms` CLI command, returning its combined output."""
    proc = subprocess.run(
        ["lms"] + list(args), capture_output=True, text=True, timeout=600
    )
    return (proc.stdout + proc.stderr).strip()


def loaded_models():
    out = lms("ps")
    ids = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if line and "/" in line:
            ids.append(line.split()[0])
    return ids


def ensure_only(model):
    """Load `model` and unload everything else, so one model holds the GPU at a time."""
    for other in loaded_models():
        if other != model:
            print("  unloading %s" % other, flush=True)
            lms("unload", other)
    if model not in loaded_models():
        print("  loading %s" % model, flush=True)
        out = lms("load", model, "-y")
        if "error" in out.lower() and model not in loaded_models():
            raise RuntimeError("could not load %s: %s" % (model, out[:200]))


def ask_terms(model, lang, base_url, timeout, stats):
    language = LANG_NAMES.get(lang, lang)
    payload = {t: TERM_GLOSS[t] for t in TERMS}
    schema = json_schema_format("glossary", {"type": "string"})
    reply = chat(
        base_url,
        model,
        [
            {"role": "system", "content": SYSTEM_PROMPT.format(language=language)},
            {"role": "user", "content": compact(payload)},
        ],
        0.0,
        timeout,
        json_mode=True,
        stats=stats,
        reasoning_effort=REASONING_EFFORT,
        seed=42,
        response_format=schema,
        # One short word or phrase per term. Uncapped, a model that loops runs to the context
        # limit; 48 tokens a term is far more than any answer needs, even in CJK.
        max_tokens=48 * len(TERMS),
    )
    out = extract_json_object(reply)
    return {t: str(v).strip() for t, v in out.items() if t in TERMS and str(v).strip()}


def build(lang, votes_by_model, models):
    """Lock terms the models agree on; record the rest as unresolved."""
    locked, unresolved = {}, {}
    for term in TERMS:
        answers = {m: votes_by_model[m].get(term) for m in models if votes_by_model.get(m, {}).get(term)}
        if not answers:
            unresolved[term] = {"reason": "no model answered", "answers": {}}
            continue
        distinct = set(answers.values())
        if len(distinct) == 1 and len(answers) == len(models):
            locked[term] = {"term": answers[models[0]], "agreement": "unanimous",
                            "voters": len(answers)}
        else:
            unresolved[term] = {"reason": "models disagree", "answers": answers}

    # An opposed pair is only safe if both sides are locked AND actually differ. If they
    # collide, the whole point of the pair is lost, so neither side is enforced.
    for a, b in OPPOSED_PAIRS:
        if a in locked and b in locked and locked[a]["term"] == locked[b]["term"]:
            collision = locked[a]["term"]
            unresolved[a] = {"reason": "collides with '%s' (both '%s')" % (b, collision),
                             "answers": {m: votes_by_model[m].get(a) for m in models}}
            unresolved[b] = {"reason": "collides with '%s' (both '%s')" % (a, collision),
                             "answers": {m: votes_by_model[m].get(b) for m in models}}
            locked.pop(a), locked.pop(b)

    forbidden = {}
    for a, b in OPPOSED_PAIRS:
        if a in locked and b in locked:
            forbidden[a] = [locked[b]["term"]]
            forbidden[b] = [locked[a]["term"]]

    return {
        "locale": lang,
        "language": LANG_NAMES.get(lang, lang),
        "models": models,
        "locked": locked,
        "forbidden": forbidden,
        "unresolved": unresolved,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", required=True, help="comma-separated locale codes")
    ap.add_argument(
        "--models",
        default="qwen/qwen3.6-27b,google/gemma-4-26b-a4b-qat,meta/muse-glimmer",
        help="comma-separated panel; each is loaded alone in turn",
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="locales asked at once per resident model (same default as translate.py)",
    )
    ap.add_argument("--out-dir", default=GLOSSARY_DIR)
    ap.add_argument("--force", action="store_true",
                    help="overwrite hand-written glossaries (they are not reproducible)")
    ap.add_argument("--no-swap", action="store_true", help="do not load/unload models via lms")
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    # A same-language locale (en-simple) has a hand-written glossary: asking a panel for "the
    # established English term for heap" answers a question nobody asked, and writing the
    # result here would overwrite the curated file that decides what the rewrite may drop.
    refuse = [L for L in langs if L in SIMPLIFY_LANGS]
    if refuse:
        print("!! %s is a same-language locale; its glossary is hand-written, not polled."
              % ", ".join(refuse), file=sys.stderr)
        print("   edit locale/glossary/<lang>.json by hand instead.", file=sys.stderr)
        return 2
    # A hand-written glossary is not reproducible: it was chosen against the corpus, term by
    # term, and a panel run would silently replace it with something measurably worse. The
    # panel is still useful as a second opinion, so the refusal points at --out-dir rather
    # than just failing.
    handwritten = []
    for lang in langs:
        path = os.path.join(args.out_dir, "%s.json" % lang)
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                if json.load(f).get("models") == []:
                    handwritten.append(lang)
        except (ValueError, OSError):
            pass
    if handwritten and not args.force:
        print("!! %s in %s %s hand-written; a panel run would overwrite them."
              % (", ".join(handwritten), args.out_dir,
                 "is" if len(handwritten) == 1 else "are"), file=sys.stderr)
        print("   write somewhere else with --out-dir and diff, or pass --force.",
              file=sys.stderr)
        return 2

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    print("panel:  %s" % ", ".join(models))
    print("langs:  %s\n" % ", ".join(langs))

    stats = Stats()
    votes = {lang: {} for lang in langs}
    # Outer loop is the model, not the language: swapping models is the expensive step, so
    # each one answers for every language while it is resident.
    for model in models:
        print("== %s" % model)
        if not args.no_swap:
            try:
                ensure_only(model)
            except Exception as exc:  # noqa: BLE001
                print("  !! skipping: %s" % exc, file=sys.stderr)
                continue
        # The languages are independent questions to one resident model, so they pipeline the
        # same way translate.py's batches do. Asking them one at a time left the GPU idle
        # between prompts: 27 sequential requests took 35 minutes, and the model swap - the
        # part that actually has to be serial - is only two of those minutes.
        def ask_one(lang, model=model):
            try:
                got = ask_terms(model, lang, args.base_url, args.timeout, stats)
                votes[lang][model] = got   # distinct key per thread; Stats has its own lock
                print("  %-8s %d/%d terms" % (lang, len(got), len(TERMS)), flush=True)
            except Exception as exc:  # noqa: BLE001
                stats.bump("failures")
                print("  %-8s FAILED: %s" % (lang, exc), file=sys.stderr)

        if args.concurrency > 1:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                list(pool.map(ask_one, langs))
        else:
            for lang in langs:
                ask_one(lang)

    print()
    total_locked = total_unresolved = 0
    for lang in langs:
        answered = [m for m in models if votes[lang].get(m)]
        result = build(lang, votes[lang], answered)
        path = os.path.join(args.out_dir, "%s.json" % lang)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
        total_locked += len(result["locked"])
        total_unresolved += len(result["unresolved"])
        print(
            "%-8s locked %2d/%d  unresolved %d  (%d model(s) answered)"
            % (lang, len(result["locked"]), len(TERMS), len(result["unresolved"]), len(answered))
        )
        for term, info in sorted(result["unresolved"].items()):
            answers = info.get("answers") or {}
            rendered = ", ".join("%s=%s" % (m.split("/")[-1], v) for m, v in answers.items() if v)
            print("           ? %-11s %s" % (term, rendered or info["reason"]))

    print("\ntotal locked %d, unresolved %d" % (total_locked, total_unresolved))
    print("written to %s/" % args.out_dir)
    print("\n" + stats.summary("glossary panel"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
