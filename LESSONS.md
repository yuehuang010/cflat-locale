# Lessons

Why this pipeline is built the way it is. [README.md](README.md) covers usage; this file
covers the reasoning, including the bugs that produced each rule. Read it before changing
the validation logic or the repair loop.

---

## 1. Mechanical checks are the gate; model scores are a hint

A model translating compiler diagnostics makes a specific, dangerous mistake: it gets one
**term** wrong in a way that inverts the meaning.

| locale | English | produced | means |
|---|---|---|---|
| zh-Hant | heap | 堆疊 | **stack** |
| zh-Hant | sink | 匯流排 | **bus** |
| ja | callee | 呼び出し側 | **caller** |
| es | decay | decadencia | **rot** |
| es | `'(function<...>)value'` | `'(function<...>)valor'` | invalid syntax |

The surrounding prose reads fluently, so reviewers score these 4 or 5 out of 5. One reviewer
**described the heap/stack error correctly in its own notes and still scored it 4.0.**

The strongest evidence is the French quote defect: `de '{3} :` where the English had
`of '{3}':` — a dropped closing quote around a code literal. The reviewer scored that message
**5/5 with no note**, and it was flagged only once a mechanical check existed for it. Any
number of review rounds would never have caught it.

So correctness is enforced mechanically. Review scores are a background signal.

---

## 2. Every `check_message` caller must pass `glossary` and `args`

`check_message(english, translated, strict_literals, glossary, args)` degrades **silently**
when the last two are omitted: it skips the glossary checks (including the strict heap/stack
one) and the rendered check, and reports clean.

`verify.py` had exactly that bug. It called `check_message(en, tr)` under a comment claiming
parity with the generator, and had therefore **never run a glossary check in its life**.
Demonstrated with Russian `heap` → `в стеке` (stack — meaning-inverting): passed the old call,
errors under the new one. Two further call sites had the same defect in weaker forms — the
end-of-run audit in `translate.py` passed `glossary` but not `args`, and `orchestrate.py`
passed `--glossary-dir` to `translate.py` but not to `verify.py`.

The pattern: **a safeguard that exists but is not wired is worse than no safeguard**, because
it reports success. Exit code 2, the glossary in `verify.py`, and the review verdict in
orchestrate's summary were all built and then left unconnected.

The same shape appeared once more in phase 1. `orchestrate.py` builds a glossary for any
locale missing one, but discarded the panel's exit code and never re-checked the files — so a
failed panel meant the whole pipeline ran with **no glossary at all**, silently skipping the
one check that catches meaning inversions, and still publishing a clean-looking locale. Phase
1 now stops unless `--skip-glossary` is passed, and the skip path says out loud which locales
are unchecked instead of printing "nothing to build".

---

## 3. A batch reply is one JSON object

If a model loops on message 3 of 6, the object is truncated and **all six parse as nothing**.

The original code did a bare `return` on parse failure, abandoning the whole batch. The
per-message retry only handled messages that parsed and *then* failed validation, so a parse
failure had no recovery path — and every repair round re-formed the identical batch and
failed identically. zh-Hans sat at 128 of its messages across every repair round for exactly
this reason: 12 stuck messages, which is 2 batches of 6.

All 12 translated correctly when asked for individually, **at the same seed and temperature**.

Two things I got wrong while diagnosing this:

- I claimed greedy decoding with a fixed seed is bit-reproducible, so a retry must reproduce
  the loop. It is not: under concurrent batching, batch composition perturbs the logits.
- I never checked the exception path, and reasoned about the retry logic instead of reading
  it. The user's objection — *"retry will just export the same message"* — was correct about
  the observed behaviour and pointed straight at the real bug.

The fix is per-message fallback: on batch failure, re-request each message alone. It fired on
fr, de, es and ru in the next real run — four of five European locales — each time recovering
messages that would otherwise have shipped missing.

**`max_tokens` does not rescue a batch, it just fails faster.** Its job is stopping a decoding
loop from running to the per-slot context limit, which at context 119552 across 4 slots is
~30k wasted tokens.

---

## 4. Quote pairing must be checked adjacently, not by counting

The rendered check compares literals *without* their quotes, because a locale may legitimately
quote with `''`, `""` or `“”` — so a half-dropped quote is invisible to it.

Counting quote characters is no use either: in French the apostrophe is a **letter**
(`l'allocation`, `D'ÉLÉMENT`), so a balance count is pure noise.

`quote_pair_diff()` looks only at the two characters adjacent to each placeholder. That
enforces symmetry without enforcing style — `「{0}」` is fine, and dropping *both* quotes is
allowed. Two bugs during implementation, both caught by a test table rather than by reading
the code:

- The elision guard (`l'{0}` is not an opening quote) used `str.isalpha()`, which is **true
  for Han characters** — it flagged the perfectly correct Chinese `“{0}”`. The guard is now
  restricted to the ASCII apostrophe, since elision is what it exists for.
- `"" in QUOTE_CLOSERS` is `True`, because the empty string is a substring of everything. A
  placeholder at end-of-string therefore read as closed. The truthiness test there is
  load-bearing, not defensive.

---

## 5. `argumentExamples` unlock the rendered check

`code_literals()` skips a quoted span containing a placeholder, because `{1}` is substituted
at runtime and cannot be required verbatim — so `'alignas(0, {1})'` is invisible to
`literal_diff`. That exemption is where corruption hides: `'alignas（0， {1}）'` passed the
placeholder, literal, length and hidden-character checks alike.

Two checks close it from different directions:

- `rendered_diff()` substitutes the sample argument, making the span concrete
  (`'alignas(0, 64)'`), then compares it like any other literal.
- `confusable_diff()` re-matches those spans with the placeholder wildcarded and reports a
  literal that is absent verbatim but present once fullwidth is folded to ASCII — corrupted,
  not dropped.

Sample arguments carry a risk worth knowing: when `{5}` was `type 'DpCircle**'`, the model
wrote `而实参的类型为 {5}`, which renders as "the argument's type is type 'DpCircle\*\*'".
Examples are context for the model, never text to substitute into the translation, and the
system prompt says so explicitly.

---

## 6. Glossary matching must tolerate inflection

Exact substring matching quietly assumes the target language does not inflect. Russian does:
the panel locked `heap=куча`, a correct translation says `в куче` (prepositional case), and
exact matching called that a **hard error and dropped the message**.

`term_present()` matches each word by its stem plus a short ending, which also covers
multi-word terms whose first word declines (`область видимости` → `области видимости`). This
cleared 9 false positives in Russian with no change to the already-published locales.

- **CJK is still matched exactly.** Those scripts do not inflect, and trimming a character
  yields a different word.
- **Derivational forms are deliberately not matched** (`déplacer` vs `déplacement` share only
  `déplac`). Stemming that aggressively risks false negatives on the strict terms, and a
  spurious warning is the cheaper error. This is why verb-vs-noun still warns.
- **Longer terms are masked before shorter ones are counted.** zh-Hant locks `heap=堆` and
  `stack=堆疊`, and `堆` is a substring of `堆疊` — a naive search finds "heap" inside the word
  for "stack", satisfying the very check that exists to catch the inversion.

**Only heap/stack are hard-enforced.** Enforcing every locked term produced false positives:
`'move'` as a quoted keyword that must stay English, `heap` inside `--heap-audit`, and
`呼叫端` vs `呼叫者` for caller, which are both correct.

---

## 7. Fullwidth punctuation is contextual, not banned

`，` and `：` are the *correct* characters in Chinese and Japanese prose — the Chinese locales
contain ~235 each and every one is right. They are a defect in exactly two places: inside a
code literal, where `）` is not a parenthesis any compiler accepts, and in a locale with no
CJK text at all, which means the model changed scripts mid-message.

A blanket homoglyph ban would flag 700+ correct characters and force a needless regeneration
of clean files. The check flags the direction that is actually wrong.

---

## 8. In cross-model repair, roles must swap

The repair loop exists because a model grading its own output is the bias that makes
single-model review untrustworthy. Getting that right took three fixes:

- **Round 2+ must read the cross report, not the phase-3 report.** Phase 4 never rewrites the
  phase-3 report (that would destroy the reviewer's full scores), so re-reading it re-flags
  identical keys forever and the loop never converges.
- **Roles alternate by round.** The flagger is always the rewriter and the other model always
  judges. Pinning the rewriter to one model deadlocks at round 2: those flags come from the
  translator and land on text the reviewer wrote, which the self-authorship guard correctly
  refuses to hand back — every round-2 key is skipped and the second round silently does
  nothing. One cross report serves every round because round N's judge is round N+1's
  rewriter.
- **Provenance must be complete.** The guard reads `<lang>.provenance.json`, and an absent
  entry is indistinguishable from "nobody wrote this" — which is exactly what lets a model be
  handed back its own prose. Recording only the keys a run produced left a 55-message file
  with **3 entries** after an incremental no-op run, so a run also backfills any key still
  unattributed.

The loop was caught grading its own work before this: a key flagged in one run was the same
message the reviewer had rewritten in the *previous* run, and the report still credited the
translator.

Reviewer feedback is passed back as `prev` / `why` / `hint`. `hint` is framed as one option
rather than an instruction, because **the reviewer never saw the placeholder and glossary
rules** and its suggested wording can be mechanically invalid; the model may return `prev`
unchanged. Worth watching: a round can produce churn rather than repair — one objection
demanded that `sink` be translated when the pipeline's own rules require it stay English.

---

## 9. Throughput findings

Measured on this machine (48 GB unified memory, LM Studio). The benchmark scripts that
produced these have been removed; the conclusions are baked into the defaults.

- **Disable thinking.** `reasoning_effort: "none"` is the only knob this build honors —
  `{"reasoning":{"enabled":false}}` and `chat_template_kwargs.thinking` are accepted and
  silently ignored. Turning it off took a 6-message batch from 474s to 16.7s (**28×**).
- **Concurrency 4.** Throughput is flat from 4 to 8 because the model is loaded with
  `PARALLEL 4`. Concurrency alone is worth 2.58×.

  | concurrency | 1 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | completion tok/s | 15.9 | 26.7 | 41.0 | 41.1 |

- **Speculative decoding does not help here** — neutral at concurrency 1, and *costs* 5–8% at
  concurrency 4, where batching already spends the compute drafting would use.
- **Use `json_schema`, not `json_object`.** This build rejects `{"type":"json_object"}`
  outright; sending it costs a 400 plus a retry on every request. The schema must match the
  reply shape — a translation returns strings, a review returns objects.
- **Reviewer choice dominates verification cost**: 55 messages, gemma 16.0s vs qwen 56.3s
  (3.5×), against an 8s model swap. Hence model-outer, language-inner loops everywhere.
- **Context length does not cost throughput when unused.** KV cache is allocated upfront at
  `context_length × parallel`, but attention compute scales with actual tokens.
- **qwen3.8-27b works as a translator but costs ~1.6× the wall time.** Measured against
  qwen3.6-27b on `it` and `ko` — the fairest comparison available, since both locales were
  translated cold from the same 147-message source with the same locked glossaries and the
  same gemma reviewer, so the translator was the only variable.

  | | it 3.6 | it 3.8 | ko 3.6 | ko 3.8 |
  |---|---|---|---|---|
  | mechanical issues | 0 | 0 | 0 | 0 |
  | avg review score | 4.58 | 4.55 | 4.69 | 4.81 |
  | flagged (≤3) | 14 | 12 | 13 | 4 |
  | translate wall | 206s | 362s | 189s | 395s |
  | generation | 30.9 tok/s | 18.5 | 37.9 tok/s | 18.1 |

  Mechanically the two are indistinguishable — 0 issues either way, which per §1 is the only
  column that gates anything. The one number favouring 3.8 (`ko` flagged 13 → 4) sits entirely
  on the metric §1 says not to trust. The speed difference is the only unambiguous result, and
  it favours 3.6. **Keep 3.6 as the default; 3.8 is a validated fallback if 3.6 goes away.**
  Roughly 80% of strings differ between the two runs (37/147 and 26/147 identical) — that is
  unpinned sampling, not a quality signal.

---

## 10. Don't document a hazard you haven't measured

The glossary is committed rather than regenerated, and the reason written into the README,
the `.gitignore` and the commit message was "the panel is not deterministic — a re-run can
lock different terms." That was reasoning from `temperature > 0`, not from evidence.

When the glossary was later deleted and rebuilt from scratch, the new panel output was
**term-for-term identical to the old one across all seven locales** — same 20 concepts, same
locked subset, same strings. I had also called the old copy "stronger" and recommended
restoring it, without ever having compared the two files.

The conclusion survived; the justification did not. The glossary is worth committing because
which terms are locked decides which translations the strict checks accept — that makes it
reviewable input, not build output. That argument holds whether or not the panel reproduces.

Two habits fall out of this. State the property you actually verified, not the one that
sounds like it follows from the mechanism. And when a claim is load-bearing enough to write
into three files, spend the thirty seconds it takes to check it — the comparison here was one
`json.load` per side.

## 11. Two process notes

**A killed orchestrator can leave children running.** After one run was killed, a
`translate.py` child survived, reparented to launchd, and ran for 19 minutes — still holding
an output path it would have overwritten with a partial file. It was found only because the
user asked what was still running. Check for orphans after killing a pipeline.

**Beware A/B tests whose arms are identical.** One benchmark passed `max_tokens=None` for its
"uncapped" arm, but the default had already been changed to apply a cap when `None` — so both
arms were capped and the comparison was void.

## 12. A locale that is not a language

`en` rewrites the English diagnostics in plain English for a reader who writes cflat
but not compilers. It reuses every mechanical check unchanged, and two assumptions that were
invisible while every locale was a foreign language surfaced immediately.

**A locked term that renders as itself is not always a tautology.** `glossary_diff` skipped
any term whose target rendering equals the English word — correct for `lambda` staying
`lambda` in French, and exactly wrong here, where "does the word *heap* survive the rewrite,
and does it come back as *stack*" is the whole question. The skip is now conditional on the
glossary's `same_language` flag; that one flag is what makes `en` a checked locale
rather than one that reports clean because nothing was enforced. The same flag flips
`glossary_prompt` from `"heap" -> heap` (noise) to `keep the word "heap"` (an instruction).

**The glossary panel cannot be pointed at it.** "What is the established English term for
heap" has no useful answer, and a run would overwrite the curated file that decides what the
rewrite is allowed to drop. `glossary.py` refuses the locale outright rather than producing
something plausible. Its `unresolved` block also carries meaning here that it does not
elsewhere: it records the plain wording each unlocked term is *meant* to become, so the file
states the intent instead of silently omitting the term.

**The `untranslated` warning inverts.** For a translation it means the model gave up. Here
five messages are already plain English (`duplicate named argument '{0}'`), and returning
them unchanged is the correct answer — the warning is the report, not a defect.

**One model quirk, one real fix.** qwen returned the id `"0"` as `".0"` on single-item repair
batches. The reply was otherwise perfect, but the key mismatch dropped the message and
reported `empty: no translation`, which points at the model's output rather than at the
envelope. `translate_batch` now recovers an id whose key is merely decorated — never one that
names a different id. Two messages were stuck behind this for three rounds.

**The prompt is where a rewrite's quality lives.** The first run produced "freeing it causes
anything to happen" (from a mapping of "undefined behavior" taken literally), dropped
"by-value" instead of rewording it, and added quotes around a bare `{3}`. None of these are
mechanically invalid, and none would be caught by a check — they were fixed by naming each
one in the prompt and re-running the affected messages through `--feedback`. Scores went
3.72 -> 4.40 with zero errors throughout, which is another reminder that the score was never
the gate.

## 13. What "unattended" actually required

The first `en` locale was finished by hand: read the output, notice the leftover
jargon, write `{key: {note, prior}}` into a file, re-run `translate.py --feedback`, repeat
four times. Every one of those steps was mechanical, and none of them needed a person — the
check already knew what was wrong, and the model needed only to be told.

**A check that produces a warning should also produce the sentence that fixes it.** The
warning detail names the finding (`'callee' is jargon here`); the repair loop appends the
advice (`reword that in plain English; keep every placeholder exactly as it is`) and sends
both as `note`. Nothing else was needed to replace the hand-written feedback files.

**The locale's decisions belong in the glossary file, not in the code.** The jargon list
arrived first as a regex in a throwaway script, then as a constant in `translate.py`, and
only then in `locale/glossary/en.json` under `avoid`. The last version is the one that
needed no new argument to `check_message` — every caller already passes the glossary — and
the only one a reviewer can read alongside the terms it is enforcing.

**Order the automatic phases by who writes last.** Style repair originally ran once, right
after translation. Cross-repair then answered the reviewer's objections and cheerfully
reintroduced the jargon that had just been removed: three of the five warnings left by the
first unattended run were in text the style pass had already cleaned. Style is now checked
again at the end, on whatever phase 4 finally wrote, by whichever model is already resident.

**Every automatic loop needs a way to give up.** A warning that comes back word-for-word
after a rewrite attempt is one the model cannot fix; re-sending it burns a round per locale
forever. Comparing the new note against the one last sent is the whole convergence argument,
and it is why the style phases cannot wedge a run: nothing they find blocks publishing, and
anything they cannot fix is printed and shipped.

**A style check must not report what it cannot allow you to fix.** The sentence-case check
substituted quoted code with a lowercase word so a span before a full stop would still read
as a sentence ending. Three of four remaining findings were then sentences that legitimately
*begin* with a quoted identifier — and capitalizing one would corrupt the code. Substituting
a word that is capitalized but ends lowercase satisfies both sides of the full stop.

**Unattended means the failure modes have to be handled, not just the happy path.** A run
nobody is watching needs the server checked before the first phase rather than discovered one
failed batch at a time, a timeout on every step so a wedged model call cannot hang the run,
and children in their own process group so a kill takes them with it (see §11 — that orphan
was found only because someone happened to ask what was still running).

Result: a from-scratch `en` with no human input publishes 55/55 clean, averaging 1.08x
the English length against 1.07x for the hand-fed version, with one style warning left and
named.

---

## 14. The key is not the whole change signal

`plan_update` rested on one sentence: the key is derived from the English, so editing a
message mints a new key and retires the old one. The key set is therefore the entire diff,
and a message present under the same key needs no work.

That is true for almost every edit and false for the one that happened. The key normalizes
punctuation away, so changing `Use {3}` to `Use '{3}'` produced **0 new and 0 retired keys**.
Eight locales reused prose written for the old English. The two locales added in the same
session translated the new English. Nothing reported anything, because from every check's
point of view each locale was internally fine — the corpus disagreed with itself, and no
check looked at more than one locale at a time.

Key derivation lives in the compiler repo, so this repo cannot fix the normalization and
should not depend on its exact rules — they can change again. What it can do is stop taking
the key's word for it: `<lang>.source.json` records a digest of the English each translation
was actually made from, and a key whose source text moved is retranslated even though the key
did not. A key with no recorded digest is left alone rather than retranslated, so adopting
the record does not re-run the whole corpus; those are backfilled after the run, which means
the drift is invisible at most once.

**An assumption that the whole incremental model rests on deserves a check, not a comment.**
The old docstring stated the premise clearly and confidently. Being written down is not the
same as being true, and nothing was comparing it against the data.

---

## 15. Some defects are only visible across messages

Every check in `check_message` reads one English/translation pair. The German regression
proves that is not enough: cross-repair rewrote `LEIHT` to `BORROWS` and `die aufgerufene
Funktion` to `der Callee`, and the result passed CLEAN.

Each layer that should have caught it had a reason not to:

- **The glossary.** `callee` and `borrow` are both `unresolved` in de — the panel did not
  agree — and an unresolved term is enforced by nothing at all. de's `avoid` map is empty,
  since `avoid` is hand-written and only `en` has one.
- **Any single-message rule.** Keeping a term in English is legitimate: ja keeps `sink`, es
  keeps `heap`. No rule that reads one string can tell the difference.
- **The score.** qwen re-scored it 4.00, and its note said `'leiht' might be more idiomatic`.
  It saw the defect and scored above the flag threshold anyway — §1, again, exactly.

What makes it a defect is that de translates `borrow` in eight of its other messages. That
comparison needs the corpus, not the message, so `term_consistency_diff` runs alongside the
per-message checks rather than inside them.

Measured over 9 translated locales x 147 messages before adding it: **3 findings, all
genuine** — the German regression, ja leaving `callee` in English mid-Japanese, es leaving
`pointee`. No false positives. Same-language locales are excluded, where English terms are
the expected output and `avoid` is the check that applies; including them added 3 findings,
all noise.

It warns rather than errors, and is repairable. A term split between two renderings is a
style wobble, not a broken build, and dropping the message would not fix a disagreement whose
other half is in a different message.

---

## 16. The glossary is hand-written, because a vote cannot pick a synonym

The panel was measured against the corpus, which is the one judge that does not depend on the
prompt: for each locale and term, the 147 translated messages already show what this locale
renders it as.

On the terms the models agreed on, the panel is good — 71 of 73 shipped locks matched the
corpus. On contested terms it agreed with the corpus **34–56%** of the time, and the failure
was not the one the design anticipated:

| failure | how often |
|---|---|
| picked a different native synonym than the corpus uses | 10–23 per model |
| kept English where the corpus translates (under-localized) | 2–10 |
| translated where the corpus keeps English (over-localized) | 1–4 |

Over-localization barely exists. The models were not reaching for English or inventing words;
they were choosing among reasonable synonyms, and **unanimity over free-form text cannot
resolve a synonym.** `de/callee` came back as *Aufgerufener* / *Aufgerufene Funktion* /
*Aufgerufene* in two separate runs — three models saying one thing, locked as nothing.

Two attempts to fix this from the prompt side both failed, and the measurements are worth
keeping so nobody repeats them:

- **Showing the panel real usage from the corpus, plus a paragraph explaining cflat's
  ownership model, made it worse.** Gemma's English-word answers went 31 → 37 of 180: the
  paragraph repeats *borrow*, *sink*, *ownership* in English, which primed the models to echo
  them. It moved `de/borrow` from *Ausleihe* to *Borrow* — the exact term the change was
  written to fix.
- **A newer translator did not help.** qwen3.8 in place of qwen3.6 scored 41% on contested
  picks against 3.6's 50%, and its better answers actively *cost* locks: where it alone moved
  to a native term the other two kept in English, unanimity broke and the term went
  unresolved. A single model improving alone loses you a lock.

Writing the terms by hand against the corpus took enforceable locks from **99 to 137**, and
`de` — which had 2 enforced terms out of 20 — from 2 to 11. The method is worth repeating:
draft, run `glossary_diff` over every message, and treat a pick that fires on half or more of
a term's uses as the author's error rather than the corpus's. That loop caught `zh-Hant` slot
(槽位, not 插槽), destructor (解構子, not 解構函式), and `ja` caller (呼び出し側, not 呼び出し元).

**A hand-written pick is a claim, and the corpus can check every one of it.** That is the
part worth keeping regardless of who writes the next glossary.

**Some pairs cannot be enforced, and saying so is better than a check that lies.** Japanese
builds both sides of caller/callee from 呼び出し: the callee is 被呼び出し側, which *contains*
呼び出し側, the caller. The opposed-pair rule reported correct Japanese as inverted, so `ja`
records the pair as deliberately dropped. Likewise `de` and `it` keep *heap* and *stack* in
English, and `glossary_diff` skips a term whose rendering equals the source — so those pairs
were never live, and the old files claimed a protection that could not fire.

## 17. What a cold retranslation found that an incremental one could not

Regenerating all ten locales from scratch, one at a time, surfaced four defects that had been
sitting in the pipeline. None of them were translation mistakes.

**An unbounded reply is a stall, not a slow answer.** `review_batch` was the one model call in
the repo without a `max_tokens` ceiling. A verify pass costs ~230 completion tokens for a
six-message batch; left uncapped, one gemma request generated 32K and turned a 54-second phase
into eleven minutes. Every other call site had a cap and a comment explaining why. The reviewer
was missed because it returns verdicts rather than text, and it never looked like a decoder.

**A cap alone trades a hang for a hole.** With the ceiling in place the runaway reply came back
as `unterminated JSON object`, and the batch — five healthy verdicts included — was dropped.
The run reported `147 → 141 reviewed`, printed `INCOMPLETE REVIEW`, and published anyway. A
batch fails as a unit even when one message provoked it, so failure now halves the batch and
retries the pieces; only a message that fails alone is given up on.

**Stemming is not inflection.** `term_present` trims a word to a prefix, which covers Russian
case endings and German compounds but not a stem that changes shape: *leihen* → *geliehen*,
*заимствование* → *заимствует*. Correct German and Russian were reported as missing terms,
and the first instinct — that the cold run had regressed — was wrong twice before it was
right once. A locked entry can now list `variants`, and the check tests the rendering rather
than one principal part. That same mechanism then made `ko` *borrow* lockable at all, which it
had not been: Hangul is matched exactly, so each inflected form had to be listed, and until
they could be, nothing stopped a run from coining 빌로우 — a phonetic transliteration that is
not a Korean word — in five messages.

**A check that only reads one side reads half the evidence.** `glossary_diff` matched the
English term as a bare word, so *"if the callee only borrows"* was not a use of *borrow* and no
locale could be faulted for what it did there. `term_consistency_diff` had used `\w{0,3}` on
that side all along. Widening it surfaced four findings across the corpus that no check had
ever been able to see.

**For a same-language locale, "identical to English" is the defect.** `untranslated` was
report-only on the grounds that an already-plain message is often best left alone — true for a
translation, wrong for `en`, whose entire job is the rewrite. It shipped 25 untranslated
messages, six more than the run before it, including *switch expression must be an integer
type*, which an earlier run had simplified to *whole number type*. Making the warning
repairable only where the glossary says `same_language` took it to 0.

The regeneration itself cleared all 25 glossary findings across the nine translated locales.
But the findings were the reason to run it, not the value of it: what the run actually bought
was four checker defects that no amount of re-translating would have fixed.

---

## 18. Escaped braces need a tokenizer, not a second regex

The compiler now escapes every literal brace by doubling it, so `{{` is one `{` the reader
sees and `{{0}}` is the literal text `{0}` — *not* placeholder 0. Scanning with `\{\d+\}`
alone reads that inner `{0}` as a placeholder and fails in both directions: it demands a
placeholder the message does not contain, and a model that doubled a *real* placeholder's
braces still matches on count.

An extra `\{\{|\}\}` counter next to the old regex does not fix that — both regexes see the
same characters and neither knows which reading is right. The fix is one left-to-right scan,
`TOKEN_RE = \{\{|\}\}|\{\d+\}`, where alternation prefers the escape at each position:
`{{0}}` tokenizes as `{{` `}}` with no placeholder, and `{{{0}}}` — a literal brace wrapped
around a real placeholder — as `{{` `{0}` `}}`. Every check goes through the helpers
(`placeholder_matches`, `split_placeholders`, `escape_counts`, `sub_placeholders`) rather
than touching a brace regex itself.

Two consequences fell out of the scan rather than being designed:

- `render()` unescapes as part of substituting, in the same pass. Doing it as a second
  `str.replace` step is wrong: `"{{{0}}}"` with the braces collapsed first re-scans into
  something that is neither the literal nor the placeholder.
- A lone `{` or `}` left after tokenizing is now an error of its own (`unescaped brace`).
  Once *every* literal brace arrives doubled, a single one can only be the model's own
  typing, and the compiler will read it as the start of a placeholder. The check skips any
  message whose English still has a stray brace, so a source string that predates the
  escaping is not held to a rule it breaks itself.

---

## 19. An open reply schema is satisfied by one property

The batch protocol sends `{"0": {...}, "1": {...}}` and asks for `{"0": "...", "1": "..."}`
back, with `response_format` set to a strict JSON schema. The schema was
`{"type": "object", "additionalProperties": {"type": "string"}}` — which an object with **one**
property satisfies. Grammar-constrained decoding is free to close the brace after the first
entry, and with short strings the model does exactly that: a batch of 8 VS Code UI strings
came back as `{"0": "chaîne de module autonome {0}"}` and the other seven were re-sent one
request at a time.

Nothing reported a defect. Every message was translated correctly in the end, the placeholder
audit was clean, and the only visible symptom was `requests: 8 ok` for 8 messages and a pile
of `empty: no translation on first try, retry 1 ok` warnings — which read as model flakiness,
not as a schema that permitted the reply.

The fix is to name the ids the batch actually sent: `properties` for each, `required` for all
of them, `additionalProperties: false`. The short reply becomes ungrammatical rather than
merely disappointing, and the same batch returns 8/8 in one request.

The compiler corpus was paying this too, less visibly — a probe there returned a malformed
`"/0"` key, which is the same decoding running loose. Long diagnostic prose apparently gives
the model enough momentum to keep going where a three-word UI string does not, so the corpus
that exposed the bug was not the corpus that had it worst; it was the one where the model had
the least reason to continue.

---

## 20. What a colon does to a translator, and four fixes that did not work

Russian shipped `$(watch) {0} view: кэшировано` — *view* left in English — while translating
*view* in the three other messages that use it. The mechanism is that the words before a
mid-string colon read as a label to be preserved: given `view: cached` alone the model
returns `view: кэшировано`, translating only the half after the colon.

It is deterministic across seeds, so re-running does not surface it and a CLEAN pipeline run
ships it. It is also **contextual**: the production batch put two `cflat: ...` strings next to
it, where keeping the word before the colon is correct, and that adjacency is enough. In a
batch of descriptive labels the same model translates it, 3/3 seeds.

Four fixes were measured on a harness that reproduces production batching, scoring Russian for
the defect and German for collateral damage:

- **Tell the model a colon is not a label.** The rule named `Register: {0}` as its example.
  German for *Register* is *Register*, so an instruction to translate it left only a wrong
  word to move to: `Registrieren:`, the verb, 3/3 seeds. Fixed one language by breaking
  another.
- **Say it more carefully** — name `cflat:` as the exception and add "keep the spelling if it
  is already correct". Russian got *worse*: 3 leftovers instead of 2.
- **Partition the batch** so product-prefixed strings do not sit with descriptive labels. No
  effect, because `cflat view refresh:` does not start with `cflat:` and stayed in the batch.
- **Another model.** `gemma-4-26b` was worse (3); `qwen3.8-27b` was identical (2) — and it
  translates the same string correctly when sent alone, which is what makes the batch, not
  the model, the thing at fault.

Two checks were prototyped and rejected on their numbers, not on taste: widening
`term_consistency_diff` to any prose word needs the minority threshold at 0.40 to see this at
all, and then reports 17 findings of which ~16 are keywords legitimately left in English; a
check aimed at the colon position specifically reports 24, dominated by the `cflat:` prefix in
Japanese. A check that cries wolf about the product name in every message is worse than the
defect it is hunting.

So it is documented in Known gaps and left alone. But isolating it further named the
mechanism exactly, and it is not composition or batch size - it is **order**:

| configuration | `view` kept |
|---|---|
| the message alone (batch of 1) | 3/3 |
| the two `view:` messages together | 0/6 |
| targets + any one other neighbour | 0/6 |
| targets + 1 to 4 unrelated fillers | 0/6 |
| the full production batch | 6/6 |
| that batch minus `cflat view served from the response cache` | 0/6 |
| the same six messages, targets moved first | 0/6 |

One string causes it. `cflat view served from the response cache` establishes *cflat view* as a
product term, and a later `view:` inherits it - so the defect is forward contamination from an
earlier item, and moving the targets ahead of it fixes the same six messages. Batch size and
unrelated neighbours do nothing.

The lesson is not about colons: **a message's translation is decided in part by what precedes
it in the batch**, and nothing in the pipeline treats that as an input. Batches are cut from
source order, so a string's neighbours are an accident of where the compiler emitted it -
arbitrary, but deterministic, which is why re-running never surfaces it and the run reports
CLEAN.

That points at a fix with no wordlists and no thresholds: translate each batch twice with the
items reversed and compare. Two orderings disagreeing IS the defect, not a proxy for it, and
the repair loop can settle those messages. It costs a second pass over the cheap phase. The
number that decides whether it is worth it - how often two orderings disagree across the
corpus - has not been measured yet.

---

## 21. A quality pass that reads the corpus rewrites the corpus

Phase 2 has been incremental since the beginning: the plan is `new + retired + edited`, and a
run with nothing to do makes no model calls. Everything after it was not, and nobody noticed,
because the phases are described by what they check rather than by what they may write.

A two-message run made this visible. `en` and `ru` came back with edits to eight messages that
had been published for weeks — `enum '{0}' is already defined` became `you have already
defined the enum '{0}'`, `ru` swapped `схемы C ABI` for `рецепта`. Nothing was wrong with
either. Three separate paths led there:

- **`repairable()` loops over the source, not over the run.** It re-derives every warning in
  the locale from what is on disk, so a message the model has never managed to fix is re-sent
  on every run forever. `en` carries a standing handful of these: `untranslated` is repairable
  only for a same-language locale (§17), and three messages have a `borrows` the simplifier
  cannot phrase away.
- **`style_repair`'s give-up guard is per-run.** It stops re-sending a warning whose text came
  back word-for-word, but `sent` is a local, so the next run starts the same argument again.
- **The phase-3 report scores the whole locale, including verdicts reused from earlier runs.**
  `flagged_keys` reads that report, so phase 4 hands a model a low-scored string it has been
  re-litigating since the run that first wrote it.

Each rewrite is validated, so none of this was *unsafe* — it was just churn, and churn in a
generated file that a human reviews as a diff is expensive in the only currency that matters
here: the diff stops being readable. A locale refresh for two new diagnostics should be a
two-line diff per locale, and reviewing 208 lines to find them is how a real regression gets
waved through.

The fix is a scope set computed once, before phase 2 writes anything (afterwards the plan is
empty by construction), and threaded through every later phase. It grows as the run works:
a message rebuilt after failing validation, or recovered in phase 5, was written by this run
and is checked like anything else it wrote.

One warning survived the scoping and had to be answered rather than deferred: `hintarg0`,
whose entire message is `hint: {0}`. The same-language `untranslated` rule (§17) demands a
rewrite, and there is nothing there to rewrite - a label and a placeholder, already as plain
as English gets. Every run flagged it, every model handed it back unchanged, and the locale
carried a permanent style warning for a message with nothing wrong with it. `simplifiable()`
now asks whether a message has any prose to put in plainer words at all, counting neither
placeholders nor quoted code, since neither is the translator's to reword. Below three words
of prose, `untranslated` goes back to report-only. That is the whole exemption: a rule that
cannot be satisfied is not a finding, it is a false positive with tenure.

What the scope does **not** do is narrow what gets *read*. `term_consistency_diff` faults a
message by comparing it against the locale's others (§15), and a review that only loaded the
new messages would have no corpus to compare against. The whole file is still read and still
scored; only the set of keys eligible for rewriting is narrowed. Corpus-wide repair remains
available as `--repair-all`, because §17 is the record of a full sweep finding four checker
defects — but that is a thing to do deliberately, not on every refresh of two strings.
