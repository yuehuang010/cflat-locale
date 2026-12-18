#!/usr/bin/env python3
"""Verify a translated locale file against locale/en-pseudo.json.

Usage:
    python3 verify.py --lang ja
    python3 verify.py --lang ja --second-opinion google/gemma-4-26b-a4b-qat \
                      --translated-by qwen/qwen4-35b-a3b

Two passes:
  1. Mechanical checks (no model): missing/extra keys, placeholder count/multiplicity
     mismatches, untranslated (identical) strings, empty values.
  2. Model review: each message is scored 1-5 for accuracy with a short note and a
     suggested fix when the score is low.

Pass several reviewers (--model a,b or --second-opinion b) to cross-check with an
independent model. A model grading its own translation is biased toward accepting it,
so name the translator with --translated-by: it is marked as self-review in the output
and the report records each reviewer's scores separately, plus every message the
reviewers disagreed about by 2 points or more.

Writes locale/<lang>.report.json and prints a summary. Exit code is non-zero when
any issue at or below --min-score (or any mechanical error) is found, so it can be
used as a CI gate.
"""

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from translate import (  # reuse the transport + parsing helpers
    DEFAULT_BASE_URL,
    LANG_NAMES,
    LOCALE_DIR,
    SIMPLIFY_LANGS,
    SOURCE,
    brace_rule,
    set_dialect,
    REASONING_EFFORT,
    Stats,
    chat,
    check_message,
    compact,
    extract_json_object,
    json_schema_format,
    load_glossary,
    term_consistency_diff,
)


def review_max_tokens(batch_size):
    """A generous ceiling on a review reply, sized from measured usage.

    A verdict is three short fields per message, and a healthy 6-message batch completes in
    ~230 completion tokens. Left uncapped, a reviewer that falls into a repetition loop runs
    to the per-slot context limit instead - one observed gemma request generated 32K tokens
    for a batch that should have cost 230, stalling the phase for minutes. The cap below
    leaves roughly 5x headroom over measured usage, so it never truncates a real verdict; its
    only job is to end a degenerate decode early. A truncated reply fails to parse, and
    run_batch already logs that batch and reviews the rest of the file.
    """
    return 256 + 160 * max(1, batch_size)

# Reviewers return an object per message, not a string, so the response schema must say so.
REVIEW_SCHEMA = json_schema_format(
    "review",
    {
        "type": "object",
        "properties": {
            "s": {"type": "integer", "minimum": 1, "maximum": 5},
            "n": {"type": "string"},
            "f": {"type": "string"},
        },
        "required": ["s", "n", "f"],
    },
)

SYSTEM_PROMPT = """You are a strict localization QA reviewer for compiler diagnostic \
messages translated from English into {language}.

For each item you receive {{"id": {{"en": ..., "tr": ..., "a": [...]}}}}, judge whether \
"tr" is a correct, natural, technically accurate {language} translation of "en".

"a" is optional and holds sample values for the {{0}}, {{1}}, ... placeholders, in order. \
Use it to picture the finished message: substitute the samples into both "en" and "tr" and \
judge how the result reads. The samples are CONTEXT ONLY - they are never part of the \
translation, and "tr" must keep its {{0}}-style placeholders rather than the sample values. \
Do not fault "tr" for not containing them.

{braces}

Score 1-5:
  5 = accurate and natural
  4 = accurate, minor wording nit
  3 = understandable but awkward or imprecise
  2 = meaning partly wrong or partly untranslated
  1 = wrong, empty, or still English

Flag as errors: changed meaning, altered/dropped/added {{0}}-style placeholders, \
translated code identifiers, keywords, CLI flags or quoted code that must stay literal, \
and text left in English.

Reply with ONLY a compact JSON object: {{"id": {{"s": <score>, "n": "<short note in \
English>", "f": "<corrected translation, or empty string if score >= 4>"}}}}. \
No markdown fences, no commentary, no reasoning. /no_think"""

SIMPLIFY_SYSTEM_PROMPT = """You are a strict QA reviewer for compiler diagnostic messages \
that have been REWRITTEN from expert English into simple English. This is not a \
translation: "tr" is still English, and being close to "en" in wording is not a defect.

The intended reader is a high-school or undergraduate student who writes programs in this \
C-like language but has never written a compiler or a library. They know variables, \
functions, types, arrays, pointers, the stack and the heap. They do not know compiler or \
standards jargon.

For each item you receive {{"id": {{"en": ..., "tr": ..., "a": [...]}}}}, judge "tr" on \
BOTH counts:
  1. same meaning as "en" - the problem AND the suggested fix, with nothing dropped, \
softened, or invented. A message that is easy to read but tells the student to do the wrong \
thing is a 1.
  2. plain language - common words, short sentences, active voice, no jargon the reader \
would have to look up ("lvalue", "ill-formed", "scope exit", "deduced", "callee", "decay", \
"pointee", "sink", "undefined behavior", "copy-construct").

"a" is optional and holds sample values for the {{0}}, {{1}}, ... placeholders, in order. \
Use it to picture the finished message: substitute the samples into both "en" and "tr" and \
judge how the result reads. The samples are CONTEXT ONLY - they are never part of the \
message, and "tr" must keep its {{0}}-style placeholders rather than the sample values. Do \
not fault "tr" for not containing them.

{braces}

These words are correct in "tr" and must NOT be reported as jargon: heap, stack, pointer, \
function, parameter, argument, type, array, variable, scope, copy, move, allocate, free.

Score 1-5:
  5 = same meaning, and a student would understand it first time
  4 = same meaning, minor wording nit
  3 = same meaning but still stiff, wordy, or carries one piece of jargon
  2 = meaning partly wrong or partly lost, or barely simplified
  1 = meaning wrong, empty, or the fix advice is gone

Flag as errors: changed or lost meaning, dropped remedy, altered/dropped/added {{0}}-style \
placeholders, reworded code identifiers, keywords, CLI flags or quoted code that must stay \
literal, and "heap" and "stack" swapped.

Reply with ONLY a compact JSON object: {{"id": {{"s": <score>, "n": "<short note>", "f": \
"<corrected rewrite, or empty string if score >= 4>"}}}}. \
No markdown fences, no commentary, no reasoning. /no_think"""


def mechanical_checks(src_messages, tr_messages, glossary=None, examples=None):
    issues = []
    for key in src_messages:
        if key not in tr_messages:
            issues.append({"key": key, "kind": "missing", "detail": "no translation present"})
    for key in tr_messages:
        if key not in src_messages:
            issues.append({"key": key, "kind": "extra", "detail": "key not in source locale"})
    for key, translated in tr_messages.items():
        if key not in src_messages:
            continue
        # Same validator the generator enforces, so verify never accepts what translate
        # would have rejected - and adding a check in one place covers both tools. The
        # glossary and sample arguments MUST be passed: without them check_message silently
        # skips the glossary checks (including the strict heap/stack one) and the rendered
        # check, and this tool would pass a locale the generator rejects.
        for severity, kind, detail in check_message(
            src_messages[key], translated, True, glossary, (examples or {}).get(key)
        ):
            issues.append({"key": key, "kind": kind, "severity": severity, "detail": detail})
    # Corpus-level, so it cannot live in check_message: the finding is that this message
    # disagrees with the locale's other messages, which one string never shows.
    issues.extend(term_consistency_diff(src_messages, tr_messages, glossary))
    return issues


def review_batch(items, language, base_url, model, temperature, timeout, json_mode=True, stats=None,
                 reasoning_effort=REASONING_EFFORT, examples=None, comments=None,
                 system_prompt=None):
    """items: list of (key, en, tr). Returns dict key -> {s, n, f}.

    Sample arguments are attached as "a" when the source provides them. Without them the
    reviewer judges a template full of {0} holes and cannot see what the message actually
    reads like once substituted - which is where a whole class of defect lives (a literal
    corrupted inside a placeholder-bearing span, or prose that only turns ungrammatical after
    substitution). They are context for judging, never text to translate.
    """
    ids = {str(n): key for n, (key, _, _) in enumerate(items)}
    payload = {}
    for n, (key, en, tr) in enumerate(items):
        entry = {"en": en, "tr": tr}
        sample = (examples or {}).get(key)
        if sample:
            entry["a"] = sample
        note = (comments or {}).get(key)
        if note:
            entry["c"] = note
        payload[str(n)] = entry
    reply = chat(
        base_url,
        model,
        [
            {"role": "system", "content": (system_prompt or SYSTEM_PROMPT).format(
                language=language, braces=brace_rule("review"))},
            {"role": "user", "content": compact(payload)},
        ],
        temperature,
        timeout,
        json_mode=json_mode,
        stats=stats,
        reasoning_effort=reasoning_effort,
        response_format=REVIEW_SCHEMA,
        max_tokens=review_max_tokens(len(items)),
    )
    out = extract_json_object(reply)
    if not isinstance(out, dict):
        raise ValueError("reply was not a JSON object")
    return {ids[n]: v for n, v in out.items() if n in ids and isinstance(v, dict)}


def prior_reviews(report_path, tr_messages):
    """Reusable verdicts from a previous report: {model: {key: entry}}.

    A verdict is reusable only when the SAME model already scored the SAME key with a
    byte-identical translation. Keys already encode the English (editing a message mints a
    new key), so translation identity plus key identity is the whole change signal - the
    same reasoning the translator's incremental plan uses.

    Being strict per-model matters: adding a second reviewer must actually review, not
    inherit the first reviewer's opinions.
    """
    if not os.path.exists(report_path):
        return {}
    try:
        with open(report_path, encoding="utf-8") as f:
            old = json.load(f)
    except (ValueError, OSError):
        return {}  # an unreadable report is not a reason to fail; just review everything
    out = {}
    for key, entry in (old.get("scores") or {}).items():
        if tr_messages.get(key) != entry.get("tr"):
            continue  # translation changed (or vanished) - must be re-reviewed
        for model, verdict in (entry.get("by_model") or {}).items():
            out.setdefault(model, {})[key] = {
                "score": verdict.get("score", 0),
                "note": verdict.get("note", ""),
                "suggestion": verdict.get("suggestion", ""),
                "en": entry.get("en", ""),
                "tr": entry.get("tr", ""),
            }
    return out


def combine(per_model, models, min_score, flag_mode):
    """Merge each reviewer's verdicts into one entry per message.

    Returns (combined, low, disagreements). A disagreement is a message the reviewers
    scored at least 2 points apart - those are the interesting ones, because they mark
    where a single model's opinion would have been taken on faith.
    """
    keys = []
    seen = set()
    for model in models:
        for key in per_model[model]:
            if key not in seen:
                seen.add(key)
                keys.append(key)

    combined = {}
    low = []
    disagreements = []
    for key in keys:
        votes = {m: per_model[m][key] for m in models if key in per_model[m]}
        if not votes:
            continue
        values = [v["score"] for v in votes.values()]
        mean = sum(values) / len(values)
        spread = max(values) - min(values)
        any_ = next(iter(votes.values()))
        entry = {
            "mean": round(mean, 2),
            "min": min(values),
            "max": max(values),
            "spread": spread,
            "by_model": {m: {"score": v["score"], "note": v["note"], "suggestion": v["suggestion"]}
                         for m, v in votes.items()},
            "en": any_["en"],
            "tr": any_["tr"],
        }
        combined[key] = entry

        if flag_mode == "all":
            flagged = all(s <= min_score for s in values)
        elif flag_mode == "mean":
            flagged = mean <= min_score
        else:
            flagged = any(s <= min_score for s in values)
        if flagged:
            low.append((key, entry))
        if spread >= 2:
            disagreements.append(
                {"key": key, "scores": {m: v["score"] for m, v in votes.items()}, "spread": spread}
            )

    return combined, low, disagreements


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, help="locale code to verify, e.g. ja")
    ap.add_argument("--language-name", help="override the human-readable language name")
    ap.add_argument(
        "--model",
        default="google/gemma-4-26b-a4b-qat",
        help="LM Studio model id; comma-separate several to run a review panel "
        "(e.g. 'google/gemma-4-26b-a4b-qat,zai-org/glm-4.7-flash'). Must not be the model "
        "that translated the file.",
    )
    ap.add_argument(
        "--second-opinion",
        metavar="MODEL",
        help="add one more reviewer model - shorthand for appending it to --model",
    )
    ap.add_argument(
        "--translated-by",
        help="model that produced the translation; a reviewer with the same id is marked "
        "as self-review in the report, since a model grading its own output is biased",
    )
    ap.add_argument(
        "--flag-mode",
        choices=["any", "all", "mean"],
        default="any",
        help="with several reviewers, flag a message when ANY model scores it low (default, "
        "most sensitive), when ALL do (most conservative), or when the MEAN is low",
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--glossary-dir", default=os.path.join(LOCALE_DIR, "glossary"),
                    help="directory of locked glossaries, so verify enforces what translate does")
    ap.add_argument("--no-glossary", action="store_true",
                    help="skip glossary checks (they are ON by default, matching the generator)")
    ap.add_argument("--file", help="translated file (default locale/<lang>.json)")
    ap.add_argument("--report", help="report path (default locale/<lang>.report.json)")
    ap.add_argument("--batch", type=int, default=6, help="messages per request")
    ap.add_argument("--concurrency", type=int, default=4, help="in-flight requests (measured optimum: 4)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--limit", type=int, help="only review the first N messages")
    ap.add_argument("--min-score", type=int, default=3, help="scores at or below this are reported as problems")
    ap.add_argument("--only-keys",
                    help="JSON list (or object) of keys; review only these, reuse the rest")
    ap.add_argument("--full-review", action="store_true",
                    help="re-review every message instead of reusing unchanged verdicts")
    ap.add_argument("--skip-model", action="store_true", help="mechanical checks only")
    ap.add_argument("--no-json-mode", action="store_true")
    ap.add_argument(
        "--reasoning-effort",
        default=REASONING_EFFORT,
        help="'none' disables the thinking block (default); pass '' to leave the model's default",
    )
    args = ap.parse_args()

    language = args.language_name or LANG_NAMES.get(args.lang, args.lang)
    tr_path = args.file or os.path.join(LOCALE_DIR, "%s.json" % args.lang)
    # A --limit run covers only part of the file, so it must not land on the full report's
    # path: a later reader cannot tell a 12-message stub from a complete 140-message pass,
    # and the real results are gone. Partial runs get their own filename unless overridden.
    if args.report:
        report_path = args.report
    elif args.limit:
        report_path = os.path.join(LOCALE_DIR, "%s.partial.report.json" % args.lang)
    else:
        report_path = os.path.join(LOCALE_DIR, "%s.report.json" % args.lang)

    with open(args.source, encoding="utf-8") as f:
        src_doc = json.load(f)
    src_messages = src_doc["messages"]
    examples = src_doc.get("argumentExamples") or {}
    # Braces mean different things in different formats; the source doc says which.
    set_dialect(src_doc.get("format") or "cflat")
    comments = src_doc.get("comments") or {}
    glossary = None if args.no_glossary else load_glossary(args.lang, args.glossary_dir)
    with open(tr_path, encoding="utf-8") as f:
        tr_messages = json.load(f)["messages"]

    models = [m.strip() for m in args.model.split(",") if m.strip()]
    if args.second_opinion and args.second_opinion not in models:
        models.append(args.second_opinion)

    print("source:   %s (%d messages)" % (args.source, len(src_messages)))
    print("checking: %s (%d messages)" % (tr_path, len(tr_messages)))
    print("reviewers: %s @ %s" % (", ".join(models), args.base_url))
    if args.translated_by:
        selfies = [m for m in models if m == args.translated_by]
        if selfies:
            print("  note: %s is grading its own translation (self-review bias)" % ", ".join(selfies))
        if not [m for m in models if m != args.translated_by]:
            print("  warning: no independent reviewer - every model here produced the translation")
    print()

    issues = mechanical_checks(src_messages, tr_messages, glossary, examples)
    print("mechanical checks: %d issue(s)" % len(issues))
    for issue in issues:
        print("  [%s] %s: %s" % (issue["kind"], issue["key"], issue["detail"]))

    # per_model[model][key] = entry. Seeded from the previous report so an unchanged message
    # is not paid for twice; phase 2 is already incremental, and re-reviewing 55 messages to
    # learn what one changed message scores wastes the whole saving.
    reusable = {} if args.full_review else prior_reviews(report_path, tr_messages)
    per_model = {m: dict(reusable.get(m, {})) for m in models}
    stats_by_model = {m: Stats() for m in models}
    pairs = []
    if not args.skip_model:
        pairs = [
            (k, src_messages[k], tr_messages[k])
            for k in src_messages
            if isinstance(tr_messages.get(k), str) and tr_messages[k].strip()
        ]
        if args.only_keys:
            with open(args.only_keys, encoding="utf-8") as f:
                wanted = json.load(f)
            wanted = set(wanted if isinstance(wanted, list) else wanted.keys())
            pairs = [p for p in pairs if p[0] in wanted]
        if args.limit:
            pairs = pairs[: args.limit]

        for model in models:
            stats = stats_by_model[model]
            scores = per_model[model]
            todo = [p for p in pairs if p[0] not in scores]
            reused = len(pairs) - len(todo)
            print("\nmodel review [%s]: %d message(s)%s"
                  % (model, len(todo),
                     " (%d reused from previous report)" % reused if reused else ""))
            state_lock = threading.Lock()
            batches = [todo[i : i + args.batch] for i in range(0, len(todo), args.batch)]

            def review_or_split(batch, i, model, stats):
                """Review a batch; on failure, halve it and review the pieces.

                A batch fails as a unit even when only one message provoked it - a reply that
                hits the token ceiling mid-object loses the verdicts for its five healthy
                neighbours too, and those messages then go unreviewed while the run still
                publishes. Splitting isolates the offender: the halves that parse are kept, and
                only a single message that fails on its own is given up on.
                """
                try:
                    return review_batch(
                        batch,
                        language,
                        args.base_url,
                        model,
                        args.temperature,
                        args.timeout,
                        json_mode=not args.no_json_mode,
                        stats=stats,
                        reasoning_effort=args.reasoning_effort,
                        examples=examples,
                        comments=comments,
                        system_prompt=(SIMPLIFY_SYSTEM_PROMPT
                                       if args.lang in SIMPLIFY_LANGS else SYSTEM_PROMPT),
                    )
                except Exception as exc:  # noqa: BLE001 - review the rest of the file anyway
                    if len(batch) == 1:
                        stats.bump("failures")
                        print("  !! message %s failed: %s" % (batch[0][0], exc), file=sys.stderr)
                        return {}
                    print("  .. batch at %d failed (%s), splitting %d message(s)"
                          % (i, exc, len(batch)), file=sys.stderr)
                    half = len(batch) // 2
                    got = review_or_split(batch[:half], i, model, stats)
                    got.update(review_or_split(batch[half:], i + half, model, stats))
                    return got

            def run_batch(index_and_batch, model=model, scores=scores, stats=stats, lock=state_lock):
                i, batch = index_and_batch
                got = review_or_split(batch, i, model, stats)

                for key, english, translated in batch:
                    verdict = got.get(key)
                    if not verdict:
                        continue
                    try:
                        score = int(verdict.get("s", 0))
                    except (TypeError, ValueError):
                        score = 0
                    entry = {
                        "score": score,
                        "note": str(verdict.get("n", "")),
                        "suggestion": str(verdict.get("f", "")),
                        "en": english,
                        "tr": translated,
                    }
                    with lock:
                        scores[key] = entry
                        stats.items += 1
                print(
                    "  reviewed %d/%d  (%.2f msg/s, %.0f tok/s)"
                    % (
                        len(scores),
                        len(pairs),
                        len(scores) / stats.wall,
                        stats.completion_tokens / stats.wall,
                    ),
                    flush=True,
                )

            if args.concurrency > 1:
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    list(pool.map(run_batch, enumerate(batches)))
            else:
                for item in enumerate(batches):
                    run_batch(item)

    combined, low, disagreements = combine(per_model, models, args.min_score, args.flag_mode)

    report = {
        "locale": args.lang,
        "language": language,
        "models": models,
        "translated_by": args.translated_by,
        "flag_mode": args.flag_mode,
        "source_count": len(src_messages),
        "translated_count": len(tr_messages),
        "mechanical_issues": issues,
        "reviewed": len(combined),
        "average_score": round(
            sum(e["mean"] for e in combined.values()) / len(combined), 2
        ) if combined else 0.0,
        "average_score_by_model": {
            m: round(sum(e["score"] for e in s.values()) / len(s), 2) if s else 0.0
            for m, s in per_model.items()
        },
        "disagreements": disagreements,
        "throughput_by_model": {
            m: {
                "wall_seconds": round(s.wall, 2),
                "requests": s.requests,
                "failed_requests": s.failures,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "reasoning_tokens": s.reasoning_tokens,
                "messages_per_second": round(s.items / s.wall, 3),
                "completion_tokens_per_second": round(s.completion_tokens / s.wall, 1),
            }
            for m, s in stats_by_model.items()
        },
        "flagged": [dict(key=k, **e) for k, e in low],
        "scores": combined,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("\n--- summary ---")
    print("mechanical issues: %d" % len(issues))
    print("reviewed:          %d" % len(combined))
    print("average score:     %.2f" % report["average_score"])
    for model in models:
        tag = " (self-review)" if model == args.translated_by else ""
        print("  %-32s %.2f%s" % (model, report["average_score_by_model"][model], tag))
    print("flagged (%s <=%d):   %d" % (args.flag_mode, args.min_score, len(low)))
    if len(models) > 1:
        print("disagreements (>=2 apart): %d" % len(disagreements))
    if not args.skip_model:
        for model in models:
            print("\n" + stats_by_model[model].summary("throughput [%s]" % model))

    for key, entry in low:
        print("\n  %s  [mean %.1f, min %d]" % (key, entry["mean"], entry["min"]))
        print("    en:  %s" % entry["en"])
        print("    tr:  %s" % entry["tr"])
        for model, v in entry["by_model"].items():
            print("    %-30s [%d] %s" % (model, v["score"], v["note"][:150]))
            if v["suggestion"]:
                print("        fix: %s" % v["suggestion"][:150])

    if len(models) > 1 and disagreements:
        print("\n--- reviewers disagreed (worth a human look) ---")
        for d in sorted(disagreements, key=lambda x: -x["spread"])[:15]:
            print("  %s  %s" % (d["key"][:45], d["scores"]))

    print("\nreport: %s" % report_path)

    # A review that scored nothing is a broken run, not a clean one. Without this, a bad
    # schema or a dead model yields "0 issues, 0 flagged, exit 0" - a file that was never
    # actually checked looks identical to one that passed.
    incomplete = []
    if not args.skip_model:
        if not combined:
            incomplete.append("no messages were scored at all")
        for model in models:
            got, want = len(per_model[model]), len(pairs)
            if got < want:
                incomplete.append("%s scored %d/%d messages" % (model, got, want))
        if stats_by_model and any(s.failures for s in stats_by_model.values()):
            incomplete.append(
                "failed requests: %s"
                % ", ".join("%s=%d" % (m, s.failures) for m, s in stats_by_model.items() if s.failures)
            )
    if incomplete:
        print("\nINCOMPLETE REVIEW - results are not trustworthy:", file=sys.stderr)
        for line in incomplete:
            print("  - %s" % line, file=sys.stderr)
        return 2

    return 1 if (issues or low) else 0


if __name__ == "__main__":
    sys.exit(main())
