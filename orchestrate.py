#!/usr/bin/env python3
"""Run the whole localization pipeline, loading one model at a time.

    python3 orchestrate.py --langs ja,ko,zh-Hans,zh-Hant,fr,de,it,es,ru

Every phase after 2 is confined to the messages THIS run wrote - see `run_scope`. Published
prose is not re-opened to answer a warning; --repair-all restores the corpus-wide sweep.

Phases:
  0. preflight - the server answers and every model id is served, before any work starts
  1. glossary  - skipped by default; --build-glossary runs the panel for a locale with none
  2. translate - one model translates every language, repairing until checks pass
  2b. style    - repairable warnings are fed back to the same model
  3. verify    - one reviewer model scores every language
  4. cross     - each model rewrites what the other flagged, roles swapping every round
  5. recover   - the other model is asked for any message still missing
  6. style     - warnings again, on whatever the cross-repair finally wrote

It is meant to run with nobody watching, so every step that used to mean "a human reads the
output and re-runs one script by hand" is a phase here, each step is killed if it hangs, and
children die with the parent rather than outliving it.

Model swaps are the expensive operation (a load is tens of seconds and evicts the GPU),
so the loop nesting is deliberate: MODEL is the outer loop and LANGUAGE the inner one
everywhere. A run over 7 languages costs 2 swaps, not 14 - the same work ordered by
language would swap on every single step.

Finished locales land in locale/output/.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import shutil
import time
import urllib.request

import translate
from translate import (DEFAULT_BASE_URL, LOCALE_DIR, SOURCE, check_message, errors_of,
                       set_dialect,
                       describe, load_glossary, load_source_digests, plan_update)

# Warnings a translator can actually act on if it is told about them, and that a human
# otherwise has to find by eye and hand-write into a feedback file. Everything else stays a
# report-only warning: 'untranslated' is often the correct answer for an already-plain
# message, and 'length' is advisory rather than a defect.
REPAIRABLE_WARNINGS = {"jargon", "sentencecase", "strayquote", "glossary", "quotes",
                       "literal", "rendered", "confusable", "inconsistent"}

# How each repairable warning should be explained to the model. The check's own detail names
# the finding; this adds what to do about it, which is the part a bare error code lacks.
WARNING_ADVICE = {
    "jargon": "reword that in plain English; keep every placeholder and quoted token exactly as it is",
    "untranslated": "you returned the English unchanged - rewrite it in plainer words, keeping every "
                    "placeholder and quoted token exactly as it is",
    "sentencecase": "capitalize the first letter of that sentence; change nothing else",
    "strayquote": "remove the quotes you added around that placeholder - single quotes mean code",
    "glossary": "use the required term",
    "quotes": "restore the missing quote character",
    "literal": "copy that code literal through character for character",
    "rendered": "the code inside that span must survive unchanged",
    "confusable": "use ASCII punctuation inside code",
    "inconsistent": "translate that term here the way the rest of this locale already does",
}

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(LOCALE_DIR, "output")
# Intermediates (build sidecars, review reports, partially finished files) stay here. Only
# the finished locale JSON is copied to OUTPUT_DIR, so that directory holds shippable files
# and nothing else - no reports, no provenance, nothing a consumer has to filter out.
WORK_DIR = os.path.join(LOCALE_DIR, "work")
GLOSSARY_DIR = os.path.join(LOCALE_DIR, "glossary")


# Every child this process has started, so a signal or a timeout can take the whole tree
# down with it. A killed orchestrator has already once left a translate.py running for 19
# minutes, reparented to launchd, still holding the output path it meant to overwrite - and
# an unattended run is exactly where nobody is watching for that.
CHILDREN = set()
STEP_TIMEOUT = 1800


def _kill_tree(proc):
    """SIGTERM the child's whole process group, then SIGKILL what is left."""
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except OSError:
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def _on_signal(signum, _frame):
    print("\n!! received signal %d - killing %d child process(es)" % (signum, len(CHILDREN)),
          file=sys.stderr, flush=True)
    for proc in list(CHILDREN):
        _kill_tree(proc)
    sys.exit(130)


def run(cmd, timeout=None):
    """Run a subprocess to completion, printing a filtered view of its output.

    The child gets its own process group so it can be killed as a unit, and a timeout so one
    wedged model call cannot hang a run that nobody is watching. Timeout is reported as 124,
    which is neither 0 nor 1, so callers treating those as "ran" cannot mistake it for one.
    """
    print("$ %s" % " ".join(cmd[1:]), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    CHILDREN.add(proc)
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout or STEP_TIMEOUT)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        out, err = proc.communicate()
    finally:
        CHILDREN.discard(proc)
    for line in (out or "").splitlines():
        if line.startswith("  ") and not line.strip().startswith("!!"):
            continue
        if line.strip():
            print("   " + line, flush=True)
    if timed_out:
        print("   !! step exceeded %ds and was killed" % (timeout or STEP_TIMEOUT),
              file=sys.stderr, flush=True)
        return 124
    if proc.returncode not in (0, 1):
        for line in (err or "").splitlines()[-8:]:
            print("   !! " + line, file=sys.stderr, flush=True)
    return proc.returncode


def preflight(models, base_url):
    """Fail before the first phase if the server or a model is not there.

    Unattended, the alternative is discovering it one failed request at a time: every batch
    retries three times, falls back to single messages, retries those, and a run that was
    never going to produce anything takes an hour to say so.
    """
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=15) as resp:
            available = {m["id"] for m in json.load(resp).get("data", [])}
    except Exception as exc:  # noqa: BLE001 - any failure here means "no usable server"
        print("!! no LM Studio server at %s (%s)" % (base_url, exc), file=sys.stderr)
        print("!! start it, or point LMSTUDIO_URL somewhere else.", file=sys.stderr)
        return False
    unknown = [m for m in models if m not in available]
    if unknown:
        print("!! model(s) not served at %s: %s" % (base_url, ", ".join(unknown)), file=sys.stderr)
        print("!! available: %s" % ", ".join(sorted(available)), file=sys.stderr)
        return False
    return True


def lms(*args):
    proc = subprocess.run(["lms"] + list(args), capture_output=True, text=True, timeout=900)
    return (proc.stdout + proc.stderr).strip()


def have_lms():
    """Is the `lms` CLI usable? Model swapping is the one step with no fallback."""
    return shutil.which("lms") is not None


def loaded_models():
    ids = []
    for line in lms("ps").splitlines()[1:]:
        line = line.strip()
        if line and "/" in line:
            ids.append(line.split()[0])
    return ids


# Explicit, because a bare `lms load` takes whatever the model last saved: qwen4 defaulted to
# 8192 tokens, which across 4 slots is ~2k each and too tight for the longer diagnostics.
LOAD_CONTEXT = 32768
LOAD_PARALLEL = 4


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
        lms("load", model, "-y", "--context-length", str(LOAD_CONTEXT),
            "--parallel", str(LOAD_PARALLEL))
        print("-- loaded in %.0fs" % (time.time() - t0), flush=True)


def outstanding(lang, out_dir, glossary_dir, source=None):
    """Keys still failing validation, so the repair loop knows whether to run again."""
    path = os.path.join(out_dir, "%s.json" % lang)
    if not os.path.exists(path):
        return None
    with open(source or SOURCE, encoding="utf-8") as f:
        doc = json.load(f)
    src = doc["messages"]
    examples = doc.get("argumentExamples") or {}
    set_dialect(doc.get("format") or "cflat")
    with open(path, encoding="utf-8") as f:
        tr = json.load(f)["messages"]
    glossary = load_glossary(lang, glossary_dir)
    bad = {}
    for key, english in src.items():
        if key not in tr:
            bad[key] = "missing"
            continue
        # The English-leak check is a heuristic that translate.py already downgrades to a warning
        # once retries are spent; it must not be able to block publishing here either.
        errs = [e for e in errors_of(check_message(english, tr[key], True, glossary,
                                                   examples.get(key))) if e[1] != "leak"]
        if errs:
            bad[key] = describe(errs)
    return bad


def simplifiable(english):
    """Is there prose here to put in plainer words, or only a label and a placeholder?

    `hint: {0}` is the whole message for `hintarg0`. It is already as plain as English gets,
    so the same-language `untranslated` rule (§17) asked for a rewrite no wording could
    satisfy: every run flagged it, every model returned it unchanged or worse, and the locale
    reported a permanent style warning for a message with nothing wrong with it. Placeholders
    and quoted code are not the translator's to reword, so they do not count as prose.
    """
    # Read through the module: set_dialect rebinds TOKEN_RE, and a name imported once would
    # still hold the cflat pattern while checking a VS Code bundle.
    prose = translate.TOKEN_RE.sub(" ", english)
    prose = translate.QUOTED_RE.sub(" ", prose)
    return len(re.findall(r"[A-Za-z]{2,}", prose)) > 2


def run_scope(lang, work_dir, source=None):
    """Keys this run is responsible for: the ones phase 2 will write, and nothing else.

    Everything after phase 2 is a quality pass, and a quality pass that reads the whole file
    re-opens settled work. `repairable` and the phase-3 report both cover the corpus, so a
    warning the model has never managed to clear - `en` has a standing handful - was re-sent
    on every run, and a nondeterministic rewrite meant published prose churned for a run that
    had two new messages in it. Scope is computed BEFORE phase 2 writes anything, because
    afterwards the plan is empty by construction.

    Same signal phase 2 plans from, so the two cannot disagree: new keys, plus keys whose
    English moved underneath a stable key. A locale with no file yet yields every key, which
    is what a cold run should do.
    """
    with open(source or SOURCE, encoding="utf-8") as f:
        src = json.load(f)["messages"]
    path = os.path.join(work_dir, "%s.json" % lang)
    existing = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = json.load(f).get("messages", {})
    new_keys, _, changed_keys, _ = plan_update(src, existing, load_source_digests(path))
    return set(new_keys) | set(changed_keys)


def repairable(lang, out_dir, glossary_dir, source=None, only=None):
    """Keys carrying a warning worth a second attempt, as a ready-to-use feedback dict.

    This is the pass a human used to do by hand: read the report, notice the leftover jargon
    or the lower-case sentence, write {key: {note, prior}} into a file, re-run with
    --feedback. Nothing about it needed a person - the check already knows what is wrong and
    the advice table knows what to ask for.
    """
    path = os.path.join(out_dir, "%s.json" % lang)
    if not os.path.exists(path):
        return {}
    with open(source or SOURCE, encoding="utf-8") as f:
        doc = json.load(f)
    src, examples = doc["messages"], doc.get("argumentExamples") or {}
    set_dialect(doc.get("format") or "cflat")
    with open(path, encoding="utf-8") as f:
        tr = json.load(f)["messages"]
    glossary = load_glossary(lang, glossary_dir)
    out = {}
    for key, english in src.items():
        if key not in tr:
            continue
        # Corpus-wide reads stay corpus-wide - `term_consistency_diff` faults a message by
        # comparing it against the locale's others (LESSONS §15), so narrowing what is READ
        # would blind it. Only what is REPAIRED narrows.
        if only is not None and key not in only:
            continue
        notes = []
        # In a same-language locale the whole job is the rewrite, so a message that comes
        # back byte-identical means the simplifier did nothing - the one place where
        # 'untranslated' is a defect rather than the correct answer for an already-plain
        # message. A cold run left 25 messages identical where the previous one left 19,
        # including 'switch expression must be an integer type', which had been simplified
        # to 'whole number type' before and is exactly what this locale exists to produce.
        repairable = set(REPAIRABLE_WARNINGS)
        if (glossary or {}).get("same_language") and simplifiable(english):
            repairable.add("untranslated")
        for severity, kind, detail in check_message(english, tr[key], True, glossary,
                                                    examples.get(key)):
            if severity != "warn" or kind not in repairable:
                continue
            advice = WARNING_ADVICE.get(kind)
            notes.append("%s - %s" % (detail, advice) if advice else detail)
        if notes:
            out[key] = {"note": "; ".join(notes), "prior": tr[key]}
    return out


def error_feedback(lang, out_dir, bad):
    """Turn mechanical errors into feedback notes for the keys that failed.

    A plain retry re-runs the same prompt and tends to reproduce the same defect; naming the
    defect usually lands it first try. The failing text is deliberately NOT sent as `prior`
    for a key that is missing - there is nothing to revise, only something to write.
    """
    path = os.path.join(out_dir, "%s.json" % lang)
    tr = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            tr = json.load(f)["messages"]
    out = {}
    for key, reason in bad.items():
        note = ("the previous attempt was rejected: %s. Fix exactly that." % reason
                if reason != "missing" else
                "an earlier attempt failed validation and was dropped; translate this one "
                "carefully, keeping every placeholder and quoted literal exactly as given")
        entry = {"note": note}
        if key in tr:
            entry["prior"] = tr[key]
        out[key] = entry
    return out


def style_repair(py, lang, model, rounds, args, done, only=None):
    """Feed a locale's repairable warnings back to `model` until they stop changing.

    Returns the keys it rewrote. Nothing here can block publishing - every finding is a
    warning and every rewrite is validated before it is written - so the loop is free to give
    up quietly, which is what the note-comparison below does.
    """
    sent = {}
    for rnd in range(1, rounds + 1):
        found = repairable(lang, args.work_dir, args.glossary_dir, args.source, only)
        # A warning that comes back word-for-word identical after a rewrite attempt is one
        # this model cannot fix, and re-sending it burns a round per locale forever.
        found = {k: v for k, v in found.items() if sent.get(k) != v["note"]}
        if not found:
            break
        print("   %s round %d: %d message(s)" % (lang, rnd, len(found)))
        fb = os.path.join(args.work_dir, "%s.style.json" % lang)
        with open(fb, "w", encoding="utf-8") as f:
            json.dump(found, f, ensure_ascii=False, indent=2)
        run([py, os.path.join(HERE, "translate.py"), "--lang", lang, "--source", args.source,
             "--batch", str(args.batch), "--concurrency", str(args.concurrency),
             "--model", model, "--out-dir", args.work_dir,
             "--glossary-dir", args.glossary_dir, "--feedback", fb])
        sent.update({k: v["note"] for k, v in found.items()})
        done.setdefault(lang, set()).update(found)
    left = repairable(lang, args.work_dir, args.glossary_dir, args.source, only)
    if left:
        print("   %s: %d message(s) still carry a style warning (not blocking)"
              % (lang, len(left)))
    return left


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
    global STEP_TIMEOUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--translator", default="qwen/qwen4-35b-a3b")
    ap.add_argument("--reviewer", default="google/gemma-4-26b-a4b-qat")
    ap.add_argument(
        "--glossary-panel",
        default="qwen/qwen4-35b-a3b,google/gemma-4-26b-a4b-qat,zai-org/glm-4.7-flash",
    )
    ap.add_argument("--source", default=SOURCE,
                    help="source of truth: en-pseudo.json, or a doc written by an adapter "
                         "such as vscode_bundle.py")
    ap.add_argument("--out-dir", default=OUTPUT_DIR, help="publish dir: final locale JSON only")
    ap.add_argument("--work-dir", default=WORK_DIR, help="staging dir for intermediates")
    ap.add_argument("--glossary-dir", default=GLOSSARY_DIR)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--repair-rounds", type=int, default=3)
    ap.add_argument("--style-rounds", type=int, default=2,
                    help="rounds of automatic repair for warnings (jargon, sentence case, "
                         "stray quotes, glossary drift)")
    ap.add_argument("--skip-style", action="store_true",
                    help="report style warnings instead of feeding them back")
    # Phase 2 has always been incremental; the quality passes were not, and re-opening a
    # published string to answer a warning no run has ever cleared is churn, not repair.
    # The sweep is still worth having on purpose (LESSONS §17 - a corpus-wide pass is what
    # found four checker defects), so it keeps a flag rather than disappearing.
    ap.add_argument("--repair-all", action="store_true",
                    help="let style and cross-model repair touch every message, not just the "
                         "ones this run translated; the corpus-wide sweep, opt-in")
    # The shipped glossaries are hand-written and committed, so building one is the rare,
    # deliberate case rather than the default. Running the panel unasked would spend three
    # model loads to overwrite a reviewed file with a vote - which is how heap/stack got
    # inverted in the first place. glossary.py refuses to touch a hand-written file, so this
    # flag only ever reaches a locale that genuinely has none.
    ap.add_argument("--build-glossary", action="store_true",
                    help="run the glossary panel for locales that have no glossary file")
    ap.add_argument("--skip-glossary", action="store_true",
                    help="accepted for compatibility; skipping is now the default")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--skip-cross", action="store_true",
                    help="do not re-translate reviewer-flagged messages with the other model")
    ap.add_argument("--cross-rounds", type=int, default=2,
                    help="cross-model repair rounds; roles swap each round, so 2 gives each "
                         "model one turn to rewrite and one turn to judge")
    ap.add_argument("--no-swap", action="store_true", help="never load/unload models")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--step-timeout", type=int, default=STEP_TIMEOUT,
                    help="seconds one translate/verify step may take before it is killed")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="do not check the server and models before starting")
    args = ap.parse_args()

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    swap = not args.no_swap
    py = sys.executable
    t0 = time.time()

    STEP_TIMEOUT = args.step_timeout
    # Unattended runs get killed - by a laptop sleeping, a CI timeout, a user's ^C. Take the
    # children with us rather than leaving one writing to an output file after we are gone.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)

    print("=" * 68)
    print("languages:  %s" % ", ".join(langs))
    print("translator: %s" % args.translator)
    print("reviewer:   %s" % args.reviewer)
    print("work:       %s" % args.work_dir)
    print("output:     %s" % args.out_dir)
    print("=" * 68)

    # ---- phase 0: preflight -------------------------------------------------
    if not args.skip_preflight:
        needed = [args.translator, args.reviewer]
        if args.build_glossary and any(
                not os.path.exists(os.path.join(args.glossary_dir, "%s.json" % L)) for L in langs):
            needed += [m.strip() for m in args.glossary_panel.split(",") if m.strip()]
        if not preflight(sorted(set(needed)), args.base_url):
            return 1
        # Without `lms` every ensure_only() raises FileNotFoundError somewhere in the middle
        # of the run. Say so now, and name the flag that makes the run legal without it.
        if swap and not have_lms():
            print("!! the `lms` CLI is not on PATH, so models cannot be loaded or unloaded.",
                  file=sys.stderr)
            print("!! install it, or pass --no-swap if every model is already resident.",
                  file=sys.stderr)
            return 1

    # ---- phase 1: glossary -------------------------------------------------
    missing = [L for L in langs if not os.path.exists(os.path.join(args.glossary_dir, "%s.json" % L))]
    if missing and args.build_glossary:
        print("\n### phase 1: glossary panel for %s" % ", ".join(missing))
        # glossary.py does its own model-outer loop internally.
        # One call covers every model and every language, including its own model loads, so it
        # is legitimately the longest step in the run - the per-step timeout would misfire.
        rc = run([py, os.path.join(HERE, "glossary.py"), "--langs", ",".join(missing),
                  "--models", args.glossary_panel, "--out-dir", args.glossary_dir],
                 timeout=args.step_timeout * 4)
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
            print("!! fix the panel, or drop --build-glossary to proceed deliberately.",
                  file=sys.stderr)
            return 1
    elif missing:
        # No glossary on disk and none asked for: allowed, but it must not read as "all
        # present". Name the flag that would build one.
        print("\n### phase 1: glossary SKIPPED - %d locale(s) have none: %s"
              % (len(missing), ", ".join(missing)))
        print("   glossary checks are off for those; heap/stack inversions will not be caught.")
        print("   pass --build-glossary to run the panel for them.")
    else:
        print("\n### phase 1: glossary - %d present, nothing to build" % len(langs))

    # ---- scope: what this run is allowed to rewrite -------------------------
    # Read BEFORE phase 2, while the on-disk locale still predates this run. Afterwards every
    # key is present and the plan is empty, so asking later would scope the run to nothing.
    scope = None if args.repair_all else {L: run_scope(L, args.work_dir, args.source)
                                          for L in langs}
    if scope is not None:
        total = sorted(set().union(*scope.values())) if scope else []
        print("\n### scope: %d message(s) this run may rewrite%s"
              % (len(total), "" if total else " - quality passes have nothing to do"))
        for lang in langs:
            if scope[lang]:
                print("   %-8s %d" % (lang, len(scope[lang])))
        print("   published messages are left alone (--repair-all sweeps the whole corpus)")

    # ---- phase 2: translate + repair ---------------------------------------
    print("\n### phase 2: translate (%s)" % args.translator)
    ensure_only(args.translator, swap)
    summary = {}
    for lang in langs:
        print("\n-- %s" % lang)
        extra = []
        for attempt in range(1, args.repair_rounds + 1):
            run([py, os.path.join(HERE, "translate.py"), "--lang", lang, "--source", args.source,
                 "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                 "--model", args.translator, "--out-dir", args.work_dir,
                 "--glossary-dir", args.glossary_dir] + extra)
            bad = outstanding(lang, args.work_dir, args.glossary_dir, args.source) or {}
            # Scope grows as the run rewrites things. A message that failed validation on
            # disk is rebuilt here even though the source never moved, and text this run
            # wrote is text this run should check - the exclusion is for settled prose.
            if scope is not None:
                scope[lang] |= set(bad)
            if not bad:
                print("   %s clean after round %d" % (lang, attempt))
                break
            print("   %d message(s) still failing after round %d" % (len(bad), attempt))
            for key, reason in list(bad.items())[:5]:
                print("     - %s: %s" % (key[:40], reason))
            if attempt < args.repair_rounds:
                # Retrying blind re-runs the same prompt and reproduces the same defect, which
                # is why recovering a stuck message used to mean a human writing the error text
                # into a feedback file. The error text is already here; send it.
                fb = os.path.join(args.work_dir, "%s.errors.json" % lang)
                with open(fb, "w", encoding="utf-8") as f:
                    json.dump(error_feedback(lang, args.work_dir, bad), f,
                              ensure_ascii=False, indent=2)
                extra = ["--feedback", fb]
                drop_failing(lang, args.work_dir, bad)
        summary[lang] = outstanding(lang, args.work_dir, args.glossary_dir, args.source) or {}

    # ---- phase 2b: style repair --------------------------------------------
    # Mechanical ERRORS are handled above; this loop answers the repairable WARNINGS - leftover
    # jargon, a lower-case sentence start, quotes invented around a placeholder, a glossary term
    # that drifted. None of them block publishing, so nothing here can wedge the pipeline; they
    # are simply the defects a person used to find by reading the output and feed back by hand.
    # Runs while the translator is still resident, so it costs no model swap.
    style = {}
    if not args.skip_style:
        print("\n### phase 2b: style repair (%s)" % args.translator)
        for lang in langs:
            style_repair(py, lang, args.translator, args.style_rounds, args, style,
                         None if scope is None else scope[lang])
            # A rewrite is validated before it is written, so this cannot introduce a
            # mechanical error - but it can leave a key missing if every attempt was rejected.
            summary[lang] = outstanding(lang, args.work_dir, args.glossary_dir, args.source) or {}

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
            # The reviewer already reuses verdicts for text that has not moved; this says the
            # same thing up front, so a locale with two new messages pays for two reviews.
            only = []
            if scope is not None:
                path = os.path.join(args.work_dir, "%s.scope.json" % lang)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(sorted(scope[lang]), f)
                only = ["--only-keys", path]
            review[lang] = run([py, os.path.join(HERE, "verify.py"), "--lang", lang, "--source", args.source,
                 "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                 "--model", args.reviewer, "--translated-by", args.translator,
                 # Without this the verify phase checks against the DEFAULT glossary dir while
                 # phase 2 used --glossary-dir, and disagrees with the generator in silence.
                 "--glossary-dir", args.glossary_dir,
                 "--file", os.path.join(args.work_dir, "%s.json" % lang),
                 "--report", os.path.join(args.work_dir, "%s.report.json" % lang)] + only)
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
    last_model = args.reviewer  # resident after phase 3, and after phase 4 if it never runs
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
                # The report carries a verdict for the whole locale, including scores reused
                # from earlier runs, so a low-scored published string would be re-translated
                # by a run that never touched it. Only this run's own work is in play.
                if scope is not None:
                    outside = [k for k in found if k not in scope[lang]]
                    if outside:
                        print("   %s: %d flagged message(s) left alone - published, not "
                              "written by this run" % (lang, len(outside)))
                    found = {k: v for k, v in found.items() if k in scope[lang]}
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
                run([py, os.path.join(HERE, "translate.py"), "--lang", lang, "--source", args.source,
                     "--batch", str(args.batch), "--concurrency", str(args.concurrency),
                     "--model", rewriter, "--out-dir", args.work_dir,
                     "--glossary-dir", args.glossary_dir, "--feedback", fb])
                repaired.setdefault(lang, set()).update(found)
                if scope is not None:
                    scope[lang] |= set(found)

            print("\n### phase 4 round %d: %s re-checks the rewrites" % (rnd, checker))
            ensure_only(checker, swap)
            for lang, found in work.items():
                keys = os.path.join(args.work_dir, "%s.crosskeys.json" % lang)
                with open(keys, "w", encoding="utf-8") as f:
                    json.dump(sorted(found), f)
                # A SEPARATE report: the phase-3 report is the reviewer's, and overwriting it
                # with a partial second-opinion pass would destroy the scores it holds.
                review[lang] = run([py, os.path.join(HERE, "verify.py"), "--lang", lang, "--source", args.source,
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
                summary[lang] = outstanding(lang, args.work_dir, args.glossary_dir, args.source) or {}
            last_model = checker

    # ---- phase 5: recover messages the translator could not produce ---------
    # A message that fails every phase-2 attempt is dropped rather than written broken, and
    # used to be recovered only by accident: phase 4 runs the OTHER model, whose todo list
    # picks up any missing key - but only for a locale that had something flagged. A locale
    # with a dropped message and a clean review never reached phase 4 at all and was simply
    # blocked from publishing until someone re-ran it by hand. Ask the other model directly.
    recovered = {}
    # A recovered message was written by this run even though it is not new to the source -
    # it was dropped as broken and rebuilt - so phase 6 is entitled to style-check it.
    recovered_keys = {}
    for lang in langs:
        bad = summary.get(lang) or {}
        if not bad:
            continue
        recovered_keys[lang] = set(bad)
        if scope is not None:
            scope[lang] |= set(bad)
        print("\n### phase 5: recover %d message(s) for %s with %s"
              % (len(bad), lang, last_model))
        ensure_only(last_model, swap)
        fb = os.path.join(args.work_dir, "%s.errors.json" % lang)
        with open(fb, "w", encoding="utf-8") as f:
            json.dump(error_feedback(lang, args.work_dir, bad), f, ensure_ascii=False, indent=2)
        run([py, os.path.join(HERE, "translate.py"), "--lang", lang, "--source", args.source,
             "--batch", "1", "--concurrency", str(args.concurrency),
             "--model", last_model, "--out-dir", args.work_dir,
             "--glossary-dir", args.glossary_dir, "--feedback", fb])
        still = outstanding(lang, args.work_dir, args.glossary_dir, args.source) or {}
        recovered[lang] = len(bad) - len(still)
        summary[lang] = still
        print("   %s: recovered %d, %d still unresolved" % (lang, recovered[lang], len(still)))

    # ---- phase 6: style repair on the cross-repaired text -------------------
    # Phase 4 answers a reviewer's objection, and a rewrite aimed at meaning happily
    # reintroduces the jargon phase 2b removed - three of the five warnings left by the first
    # unattended run came in this way, all of them from text phase 2b had already cleaned.
    # Style is therefore checked LAST, on whatever phase 4 finally wrote. The resident model
    # does the work: the alternative is a model swap to fix a lower-case letter.
    if not args.skip_style and (repaired or recovered):
        print("\n### phase 6: style repair after cross-repair (%s)" % last_model)
        for lang in sorted(set(repaired) | set(recovered)):
            style_repair(py, lang, last_model, args.style_rounds, args, style,
                         None if scope is None else scope[lang])
            summary[lang] = outstanding(lang, args.work_dir, args.glossary_dir, args.source) or {}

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
    if style:
        print("style repair: %s"
              % ", ".join("%s=%d" % (l, len(k)) for l, k in sorted(style.items())))
    print("%-9s %-8s %-12s %-7s %-9s %s"
          % ("locale", "status", "review", "style", "repaired", "unresolved"))
    ok = True
    REVIEW = {0: "clean", 1: "issues", 2: "DID NOT RUN"}
    for lang in langs:
        bad = summary.get(lang) or {}
        rc = review.get(lang)
        left = repairable(lang, args.work_dir, args.glossary_dir, args.source)
        # Mechanical failures block; a broken review does not block publishing (the
        # translation may be perfectly good and the reviewer simply died) but it must never
        # be reported as a pass, so it still fails the run.
        ok = ok and not bad and rc != 2
        state = "skipped" if rc is None else REVIEW.get(rc, "rc=%s" % rc)
        # The style column is what is LEFT, not what was fixed: a number here is the count a
        # human would otherwise have had to find by reading the file.
        print("%-9s %-8s %-12s %-7s %-9s %s"
              % (lang, "CLEAN" if not bad else "FAILED", state, len(left) or "",
                 len(repaired.get(lang, ())) or "", len(bad) or ""))
        for key, reason in list(bad.items())[:3]:
            print("            %s: %s" % (key[:40], reason))
    print("\ntotal wall time %.0fs" % (time.time() - t0))
    print("published %d/%d locale(s) to %s" % (len(published), len(langs), args.out_dir))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
