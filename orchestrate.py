#!/usr/bin/env python3
"""Run the whole localization pipeline, loading one model at a time.

    python3 orchestrate.py --langs ja,zh-Hans,zh-Hant,fr,de,es,ru

Phases:
  1. glossary  - panel of models agrees on terminology (skipped if already built)
  2. translate - one model translates every language, repairing until checks pass
  3. verify    - one reviewer model scores every language

Model swaps are the expensive operation (a load is tens of seconds and evicts the GPU),
so the loop nesting is deliberate: MODEL is the outer loop and LANGUAGE the inner one
everywhere. A run over 7 languages costs 2 swaps, not 14 - the same work ordered by
language would swap on every single step.

Finished locales land in locale/output/.
"""

import argparse
import json
import os
import subprocess
import sys
import shutil
import time

from translate import LOCALE_DIR, SOURCE, check_message, errors_of, describe, load_glossary

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(LOCALE_DIR, "output")
# Intermediates (build sidecars, review reports, partially finished files) stay here. Only
# the finished locale JSON is copied to OUTPUT_DIR, so that directory holds shippable files
# and nothing else - no reports, no provenance, nothing a consumer has to filter out.
WORK_DIR = os.path.join(LOCALE_DIR, "work")
GLOSSARY_DIR = os.path.join(LOCALE_DIR, "glossary")


def run(cmd, quiet_prefixes=("  ", "reviewed")):
    """Run a subprocess, streaming a filtered view of its output."""
    print("$ %s" % " ".join(cmd[1:]), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in (proc.stdout or "").splitlines():
        if line.startswith("  ") and not line.strip().startswith("!!"):
            continue
        if line.strip():
            print("   " + line, flush=True)
    if proc.returncode not in (0, 1):
        for line in (proc.stderr or "").splitlines()[-8:]:
            print("   !! " + line, file=sys.stderr, flush=True)
    return proc.returncode


def lms(*args):
    proc = subprocess.run(["lms"] + list(args), capture_output=True, text=True, timeout=900)
    return (proc.stdout + proc.stderr).strip()


def loaded_models():
    ids = []
    for line in lms("ps").splitlines()[1:]:
        line = line.strip()
        if line and "/" in line:
            ids.append(line.split()[0])
    return ids


def ensure_only(model, enabled=True):
    """Make `model` the only resident model. The single most expensive step in the run."""
    if not enabled:
        return
    current = loaded_models()
    if current == [model]:
        return
    for other in current:
        if other != model:
            print("-- unloading %s" % other, flush=True)
            lms("unload", other)
    if model not in loaded_models():
        print("-- loading %s" % model, flush=True)
        t0 = time.time()
        lms("load", model, "-y")
        print("-- loaded in %.0fs" % (time.time() - t0), flush=True)


def outstanding(lang, out_dir, glossary_dir):
    """Keys still failing validation, so the repair loop knows whether to run again."""
    path = os.path.join(out_dir, "%s.json" % lang)
    if not os.path.exists(path):
        return None
    with open(SOURCE, encoding="utf-8") as f:
        doc = json.load(f)
    src = doc["messages"]
    examples = doc.get("argumentExamples") or {}
    with open(path, encoding="utf-8") as f:
        tr = json.load(f)["messages"]
    glossary = load_glossary(lang, glossary_dir)
    bad = {}
    for key, english in src.items():
        if key not in tr:
            bad[key] = "missing"
            continue
        errs = errors_of(check_message(english, tr[key], True, glossary, examples.get(key)))
        if errs:
            bad[key] = describe(errs)
    return bad


def drop_failing(lang, out_dir, bad):
    """Remove failing messages so the resumable translator regenerates exactly those."""
    path = os.path.join(out_dir, "%s.json" % lang)
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    for key in bad:
        doc["messages"].pop(key, None)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")


def authored_by(work_dir, lang, model):
    """Keys `model` itself produced, from the provenance sidecar translate.py maintains."""
    path = os.path.join(work_dir, "%s.provenance.json" % lang)
    if not os.path.exists(path):
        return set()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (ValueError, OSError):
        return set()
    return {k for k, m in data.items() if m == model}


def flagged_keys(report_path):
    """Keys a reviewer scored low, with its objection, ready to feed back to a translator."""
    if not os.path.exists(report_path):
        return {}
    try:
        with open(report_path, encoding="utf-8") as f:
            rep = json.load(f)
    except (ValueError, OSError):
        return {}
    out = {}
    for item in rep.get("flagged") or []:
        by_model = item.get("by_model") or {}
        # Take the harshest reviewer's reasoning - it is the one with an objection to answer.
        worst = min(by_model.values(), key=lambda v: v.get("score", 5), default=None)
        if not worst:
            continue
        out[item["key"]] = {
            "note": worst.get("note", ""),
            "suggestion": worst.get("suggestion", ""),
            "prior": item.get("tr", ""),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--translator", default="qwen/qwen3.6-27b")
    ap.add_argument("--reviewer", default="google/gemma-4-26b-a4b-qat")
    ap.add_argument(
        "--glossary-panel",
        default="qwen/qwen3.6-27b,google/gemma-4-26b-a4b-qat,meta/muse-glimmer",
    )
    ap.add_argument("--out-dir", default=OUTPUT_DIR, help="publish dir: final locale JSON only")
    ap.add_argument("--work-dir", default=WORK_DIR, help="staging dir for intermediates")
    ap.add_argument("--glossary-dir", default=GLOSSARY_DIR)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--repair-rounds", type=int, default=3)
    ap.add_argument("--skip-glossary", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--skip-cross", action="store_true",
                    help="do not re-translate reviewer-flagged messages with the other model")
    ap.add_argument("--cross-rounds", type=int, default=2,
                    help="cross-model repair rounds; roles swap each round, so 2 gives each "
                         "model one turn to rewrite and one turn to judge")
    ap.add_argument("--no-swap", action="store_true", help="never load/unload models")
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    swap = not args.no_swap
    py = sys.executable
    t0 = time.time()

    print("=" * 68)
    print("languages:  %s" % ", ".join(langs))
    print("translator: %s" % args.translator)
    print("reviewer:   %s" % args.reviewer)
    print("work:       %s" % args.work_dir)
    print("output:     %s" % args.out_dir)
    print("=" * 68)

    # ---- phase 1: glossary -------------------------------------------------
    missing = [L for L in langs if not os.path.exists(os.path.join(args.glossary_dir, "%s.json" % L))]
    if missing and not args.skip_glossary:
        print("\n### phase 1: glossary panel for %s" % ", ".join(missing))
        # glossary.py does its own model-outer loop internally.
        rc = run([py, os.path.join(HERE, "glossary.py"), "--langs", ",".join(missing),
                  "--models", args.glossary_panel, "--out-dir", args.glossary_dir])
        # Stop if the panel produced nothing. Translating without a locked glossary is not a
        # degraded run, it is an UNCHECKED one: check_message silently skips the glossary
        # checks when it has no terms, so the strict heap/stack check - the only one that
        # catches a meaning inversion - is off, and the locale still reports clean.
        still = [L for L in missing
                 if not os.path.exists(os.path.join(args.glossary_dir, "%s.json" % L))]
        if still:
            print("\n!! glossary panel failed (exit %d); no glossary for %s"
                  % (rc, ", ".join(still)), file=sys.stderr)
            print("!! refusing to continue: those locales would be translated with the "
                  "heap/stack check silently disabled and would still report clean.",
                  file=sys.stderr)
            print("!! fix the panel, or pass --skip-glossary to proceed deliberately.",
                  file=sys.stderr)
            return 1
    elif missing:
        # --skip-glossary with nothing on disk: allowed, but it must not read as "all present".
        print("\n### phase 1: glossary SKIPPED - %d locale(s) have none: %s"
              % (len(missing), ", ".join(missing)))
        print("   glossary checks are off for those; heap/stack inversions will not be caught.")
    else:
        print("\n### phase 1: glossary - %d present, nothing to build" % len(langs))

    # ---- phase 2: translate + repair ---------------------------------------
    print("\n### phase 2: translate (%s)" % args.translator)
    ensure_only(args.translator, swap)
    summary = {}
    for lang in langs:
        print("\n-- %s" % lang)
        for attempt in range(1, args.repair_rounds + 1):
            run([py, os.path.join(HERE, "translate.py"), "--lang", lang,
                 "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                 "--model", args.translator, "--out-dir", args.work_dir,
                 "--glossary-dir", args.glossary_dir])
            bad = outstanding(lang, args.work_dir, args.glossary_dir) or {}
            if not bad:
                print("   %s clean after round %d" % (lang, attempt))
                break
            print("   %d message(s) still failing after round %d" % (len(bad), attempt))
            for key, reason in list(bad.items())[:5]:
                print("     - %s: %s" % (key[:40], reason))
            if attempt < args.repair_rounds:
                drop_failing(lang, args.work_dir, bad)
        summary[lang] = outstanding(lang, args.work_dir, args.glossary_dir) or {}

    # ---- phase 3: verify ---------------------------------------------------
    # verify.py's exit code carries a distinction worth keeping: 0 clean, 1 issues found,
    # and 2 "the review scored nothing - results are not trustworthy". That last one exists so
    # a broken review cannot look like a passing one, and discarding it here would throw away
    # the whole point of having it.
    review = {}
    if not args.skip_verify:
        print("\n### phase 3: verify (%s)" % args.reviewer)
        ensure_only(args.reviewer, swap)
        for lang in langs:
            review[lang] = run([py, os.path.join(HERE, "verify.py"), "--lang", lang,
                 "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                 "--model", args.reviewer, "--translated-by", args.translator,
                 # Without this the verify phase checks against the DEFAULT glossary dir while
                 # phase 2 used --glossary-dir, and disagrees with the generator in silence.
                 "--glossary-dir", args.glossary_dir,
                 "--file", os.path.join(args.work_dir, "%s.json" % lang),
                 "--report", os.path.join(args.work_dir, "%s.report.json" % lang)])
            if review[lang] == 2:
                print("   !! %s: REVIEW DID NOT RUN - scores below are meaningless" % lang,
                      file=sys.stderr, flush=True)

    # ---- phase 4: cross-model repair ---------------------------------------
    # Each model checks the other's work, and the two ROLES SWAP every round:
    #
    #   round 1  reviewer   flagged the translator's text -> reviewer   rewrites, translator checks
    #   round 2  translator flagged the reviewer's   text -> translator rewrites, reviewer   checks
    #
    # The flagger is always the rewriter (it gets to show what it wanted, with its own
    # objection supplied as context) and the OTHER model always scores the result, so no
    # model ever grades its own output - the bias that made single-model review untrustworthy.
    # Pinning the rewriter to one model instead would deadlock at round 2: round 2's flags come
    # from the translator and land on text the reviewer wrote, which the self-authorship guard
    # below correctly refuses to hand back to the reviewer.
    repaired = {}
    if not args.skip_verify and not args.skip_cross:
        for rnd in range(1, args.cross_rounds + 1):
            # Round 1 acts on the reviewer's phase-3 verdict. Later rounds MUST act on the
            # cross-check instead: phase 4 never rewrites the phase-3 report (that would
            # destroy the reviewer's full scores), so re-reading it would re-flag the same
            # keys forever and the loop would never converge. One cross report file suffices
            # because round N's checker is round N+1's rewriter - each round reads the
            # objections raised against it by the model that is about to answer them.
            rewriter = args.reviewer if rnd % 2 else args.translator
            checker = args.translator if rnd % 2 else args.reviewer
            name = "%s.report.json" if rnd == 1 else "%s.cross.report.json"
            work = {}
            for lang in langs:
                found = flagged_keys(os.path.join(args.work_dir, name % lang))
                # A model never re-edits a string it wrote itself, in this run or an earlier
                # one: that is self-review wearing a repair hat, and it re-edits the same
                # string on every invocation. Provenance is on disk and translate.py updates
                # it as each round lands, so this covers within-run repeats too.
                mine = authored_by(args.work_dir, lang, rewriter)
                skipped = [k for k in found if k in mine]
                if skipped:
                    print("   %s: %d flagged message(s) skipped - %s wrote them itself"
                          % (lang, len(skipped), rewriter))
                found = {k: v for k, v in found.items() if k not in mine}
                if found:
                    work[lang] = found
            if not work:
                print("\n### phase 4: cross-model repair - nothing flagged")
                break
            print("\n### phase 4 round %d: %s re-translates %d flagged message(s)"
                  % (rnd, rewriter, sum(len(v) for v in work.values())))
            ensure_only(rewriter, swap)          # already resident after the previous step
            for lang, found in work.items():
                fb = os.path.join(args.work_dir, "%s.feedback.json" % lang)
                with open(fb, "w", encoding="utf-8") as f:
                    json.dump(found, f, ensure_ascii=False, indent=2)
                print("   %s: %d message(s)" % (lang, len(found)))
                run([py, os.path.join(HERE, "translate.py"), "--lang", lang,
                     "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                     "--model", rewriter, "--out-dir", args.work_dir,
                     "--glossary-dir", args.glossary_dir, "--feedback", fb])
                repaired.setdefault(lang, set()).update(found)

            print("\n### phase 4 round %d: %s re-checks the rewrites" % (rnd, checker))
            ensure_only(checker, swap)
            for lang, found in work.items():
                keys = os.path.join(args.work_dir, "%s.crosskeys.json" % lang)
                with open(keys, "w", encoding="utf-8") as f:
                    json.dump(sorted(found), f)
                # A SEPARATE report: the phase-3 report is the reviewer's, and overwriting it
                # with a partial second-opinion pass would destroy the scores it holds.
                review[lang] = run([py, os.path.join(HERE, "verify.py"), "--lang", lang,
                                    "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                                    "--model", checker, "--translated-by", rewriter,
                                    "--glossary-dir", args.glossary_dir,
                                    "--only-keys", keys,
                                    "--file", os.path.join(args.work_dir, "%s.json" % lang),
                                    "--report", os.path.join(args.work_dir,
                                                             "%s.cross.report.json" % lang)])
            # Mechanical validity is still the gate - a rewrite that breaks a placeholder is
            # worse than the wording it fixed, so re-run the same check phase 2 used.
            for lang in work:
                summary[lang] = outstanding(lang, args.work_dir, args.glossary_dir) or {}

    # ---- publish -----------------------------------------------------------
    # A locale is copied out only once it passes validation, so a failed run leaves the
    # previously published file untouched rather than replacing it with a broken one.
    print("\n### publish -> %s" % args.out_dir)
    published = []
    for lang in langs:
        src = os.path.join(args.work_dir, "%s.json" % lang)
        if summary.get(lang):
            print("   %-8s SKIPPED (%d unresolved)" % (lang, len(summary[lang])))
            continue
        if not os.path.exists(src):
            print("   %-8s SKIPPED (not built)" % lang)
            continue
        shutil.copyfile(src, os.path.join(args.out_dir, "%s.json" % lang))
        published.append(lang)
        print("   %-8s published" % lang)

    # ---- summary -----------------------------------------------------------
    print("\n" + "=" * 68)
    if repaired:
        print("cross-model repair: %s"
              % ", ".join("%s=%d" % (l, len(k)) for l, k in sorted(repaired.items())))
        # Which model wrote which message is no longer a single answer once roles alternate,
        # so point at the file that actually records it per key rather than guessing.
        print("  (per-message authorship: %s/<lang>.provenance.json)" % args.work_dir)
    print("%-9s %-8s %-12s %-9s %s"
          % ("locale", "status", "review", "repaired", "unresolved"))
    ok = True
    REVIEW = {0: "clean", 1: "issues", 2: "DID NOT RUN"}
    for lang in langs:
        bad = summary.get(lang) or {}
        rc = review.get(lang)
        # Mechanical failures block; a broken review does not block publishing (the
        # translation may be perfectly good and the reviewer simply died) but it must never
        # be reported as a pass, so it still fails the run.
        ok = ok and not bad and rc != 2
        state = "skipped" if rc is None else REVIEW.get(rc, "rc=%s" % rc)
        print("%-9s %-8s %-12s %-9s %s"
              % (lang, "CLEAN" if not bad else "FAILED", state,
                 len(repaired.get(lang, ())) or "", len(bad) or ""))
        for key, reason in list(bad.items())[:3]:
            print("            %s: %s" % (key[:40], reason))
    print("\ntotal wall time %.0fs" % (time.time() - t0))
    print("published %d/%d locale(s) to %s" % (len(published), len(langs), args.out_dir))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
