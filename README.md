# cflat-locale

Machine translation of the cflat compiler's diagnostic messages, driven by local models
served by [LM Studio](https://lmstudio.ai/), with mechanical validation strong enough that
a locale can be shipped by someone who does not read the language.

`locale/en-pseudo.json` is the source of truth. Everything else is generated.

This file covers usage. [LESSONS.md](LESSONS.md) covers why the pipeline is shaped this way —
read it before changing the validation logic or the repair loop.

---

## Quick start

```bash
python3 orchestrate.py --langs ja,ko,zh-Hans,zh-Hant,fr,de,it,es,ru,en
```

(`en` is not a language — it is the same English in plain words, for readers who are
not compiler authors. See [en](#en-a-locale-that-is-not-a-language).)

These ten cover the same languages VS Code ships. Locale codes here are BCP-47, which differs
from VS Code's spelling in three places — map them at the consumer, not in this repo:

| VS Code | here |
|---|---|
| `en-US` | `en` |
| `zh-CN` | `zh-Hans` |
| `zh-TW` | `zh-Hant` |
| `fr` `de` `it` `ja` `ko` `ru` `es` | unchanged |

Runs the whole pipeline and leaves shippable files in `locale/output/`. Re-running is cheap:
only messages that are new, retired, or edited cost anything, so a no-op run makes zero model
calls. "Edited" is not the same as "new": a punctuation-only edit keeps its key, so each
locale also records the English it was translated from and redoes anything that moved
underneath it ([LESSONS §14](LESSONS.md#14-the-key-is-not-the-whole-change-signal)).

That scope is the *whole* run, not just the translate phase: style repair, review and
cross-model repair are confined to the messages this run wrote, so published prose is never
re-opened to answer a warning ([LESSONS §21](LESSONS.md#21-a-quality-pass-that-reads-the-corpus-rewrites-the-corpus)).
`--repair-all` restores the corpus-wide sweep when you want one.

Requires LM Studio serving on `http://localhost:1234` (override with `LMSTUDIO_URL`), the
`lms` CLI on `PATH` for model load/unload, and Python 3.9+ (standard library only).

`update-locales.sh` is the whole job against a checkout of the compiler beside this one: it
copies in `en-pseudo.json`, runs the pipeline, copies the locales back, and then does the
same for the extension's VS Code bundle via the adapter ([below](#a-second-format-vs-code-l10n)).
Both corpora, one command; extra flags are passed through to both runs.

```bash
./update-locales.sh                 # both corpora
./update-locales.sh --skip-cross    # ...and anything orchestrate.py takes
```

The VS Code half translates one locale fewer. `en` is plain English for readers who are not
compiler authors, and the extension's English *is* the source doc — exporting it would
overwrite the strings the rest were translated from.

---

## Pipeline

```
en-pseudo.json ─> glossary ─> translate ─> style ─> verify ─> cross-repair ─> recover ─> style ─> output/
                  (3 vote)    (+ repair)   (warns)  (score)   (models swap)   (other)   (again)
```

`orchestrate.py` runs all of it, one model resident at a time. The individual scripts below
are also usable standalone.

### orchestrate.py

```bash
python3 orchestrate.py --langs ja,fr \
    --translator qwen/qwen4-35b-a3b --reviewer google/gemma-4-26b-a4b-qat
```

| flag | default | effect |
|---|---|---|
| `--langs` | — | comma-separated locale codes |
| `--translator` / `--reviewer` | qwen4 / gemma | the two models; they must differ |
| `--out-dir` | `locale/output` | publish dir, final locale JSON only |
| `--work-dir` | `locale/work` | staging dir for intermediates |
| `--repair-rounds` | 3 | retry rounds for mechanically-invalid messages |
| `--style-rounds` | 2 | rounds of automatic repair for warnings (jargon, sentence case, stray quotes, glossary drift) |
| `--cross-rounds` | 2 | cross-model repair rounds (see below) |
| `--step-timeout` | 1800 | seconds one translate/verify step may take before it is killed |
| `--skip-verify` / `--skip-cross` / `--skip-style` | off | skip a phase |
| `--repair-all` | off | let the quality passes touch every message, not just this run's |
| `--build-glossary` | off | run the glossary panel for locales that have none |
| `--skip-preflight` | off | do not check the server and models before starting |
| `--no-swap` | off | never load/unload models |

A locale is copied to `--out-dir` **only after it passes validation**, so a failed run leaves
the previously published file intact. Exit is non-zero if any locale is incomplete, has
mechanical errors, or its review did not run.

Model is the outer loop and language the inner one, so ten languages cost 2 model swaps
rather than 20.

The translator is `qwen/qwen4-35b-a3b`, a mixture-of-experts model (about 3B active
parameters): ~6-8x the throughput of the dense qwen3.6/3.8-27b models it replaced, but it makes
more first-try mistakes. `translate.py` compensates - extra validators (English left in a
sentence, wrong script, English replies), retries that carry the validator's objection and, from
the second retry, `reasoning_effort: low`. The reviewer must be a different model
(`google/gemma-4-26b-a4b-qat`); the qwen3.x models are no longer used anywhere in the pipeline.
Load Qwen4 with `lms load qwen/qwen4-35b-a3b --context-length 32768 --parallel 4` if loading it
by hand - the 8192 default leaves each of the 4 slots about 2k tokens.

**It is meant to run unattended**, so the paths a human used to walk are wired in:

| what used to need a person | what runs instead |
|---|---|
| notice a wedged message, write the error into a feedback file, re-run | phase 2 feeds each rejection's own error text back on the next round |
| read the output, spot leftover jargon or a lower-case sentence, hand-write feedback | phase 2b/6 turn every repairable warning into feedback automatically |
| re-run `translate.py --feedback` by hand for a message dropped with nothing flagged | phase 5 asks the *other* model for exactly those keys |
| discover mid-run that LM Studio is down or a model name is wrong | preflight checks the server and every model id before phase 1 |
| find a `translate.py` still running after the orchestrator was killed | children run in their own process group and are killed with it, and each step has `--step-timeout` |

Nothing in the automatic paths can wedge the pipeline: every rewrite is validated before it
is written, and a warning that comes back word-for-word after an attempt is dropped rather
than retried forever. What is left over is printed and published, not hidden — the `style`
column in the summary is the count of warnings **still there**.

### glossary.py

```bash
python3 glossary.py --langs zh-Hant,fr --out-dir /tmp/panel
```

Three models are independently asked for the established term for 20 concepts. Terms all
three agree on are **locked** and enforced; disagreements are recorded and not enforced.

**The shipped glossaries are hand-written and this script no longer produces them.** It
refuses to overwrite a hand-written file (`"models": []`) unless given `--force`, so use
`--out-dir` and diff. The panel settles common terms well, but on contested ones it matched
how the locale actually renders the term only 34–56% of the time, and its usual failure was
choosing a different native synonym rather than choosing English over native — which is the
one thing unanimity cannot filter. Writing the terms by hand against the corpus took the
enforceable count from 99 to 137. See
[LESSONS §16](LESSONS.md#16-the-glossary-is-hand-written-because-a-vote-cannot-pick-a-synonym).

**`orchestrate.py` skips this phase by default.** The nine shipped glossaries are
hand-written and committed, so the panel has nothing to add: running it unasked would spend
three model loads to overwrite a reviewed file with a vote, which is how heap/stack came to be
inverted in the first place. Pass `--build-glossary` for a locale that genuinely has none.
When it does run and the panel produces nothing, the pipeline **stops** — translating without
a glossary is not a degraded run but an unchecked one, since the strict heap/stack check is
skipped and the locale still reports clean. A run without the flag says plainly which locales
have no glossary and that their checks are off.

Terminology is a closed set, so it can be settled once and then enforced forever. **Commit
`locale/glossary/` rather than regenerating it**: which terms are locked decides which
translations the strict checks accept, so it belongs to the same review as the locale files
it validated. Two independent panel runs here produced term-for-term identical output across
all 7 locales, so it does reproduce in practice — but sampling is not pinned, and a
regeneration that quietly locked one term differently would change enforcement with nothing
to show for it in a diff.

Terms that fail unanimity are recorded as `unresolved` and simply not enforced, with no
retry — which is why `de` has no locked `stack` and `es` no locked `heap`, leaving each able
to catch a heap/stack inversion in only one direction.

A locked term may carry `variants`: extra accepted renderings for a stem the matcher cannot
reach by trimming, since `term_present` matches a prefix rather than conjugating. German
*leihen* becomes *geliehen*, Russian *заимствование* becomes *заимствует*, and Korean is
matched exactly, so every inflected form has to be listed there. Without them the check
reports correct translations as missing terms — and for `ko` it is what makes `borrow`
lockable at all.

### translate.py

```bash
python3 translate.py --lang ja                        # writes locale/ja.json
python3 translate.py --lang ja --out-dir locale/work  # writes to a staging dir
```

| flag | default | effect |
|---|---|---|
| `--model` | qwen/qwen4-35b-a3b | LM Studio model id |
| `--batch` / `--concurrency` | 6 / 4 | messages per request, requests in flight |
| `--glossary-dir` / `--no-glossary` | `locale/glossary` | locked terminology |
| `--retry-attempts` | 3 | per-message retries before dropping |
| `--feedback FILE` | — | `{key: {note, suggestion, prior}}`; forces those keys to retranslate |
| `--overwrite` | off | retranslate keys already present in the output |
| `--limit N` | — | only translate the first N untranslated messages |
| `--no-examples` | off | ignore `argumentExamples` |

Every message is validated before it is written. A failure is retried alone, and if it still
fails it is **dropped rather than written broken** — so a short output file is the signal
that something needs attention.

`--feedback` is the escape hatch when a model reproduces the same defect on every retry:
supply the error text as `note` and it usually lands first try.

### verify.py

```bash
python3 verify.py --lang ja                     # mechanical + model review
python3 verify.py --lang ja --skip-model        # mechanical only, no model
python3 verify.py --lang ja --model a,b         # two reviewers
```

| flag | default | effect |
|---|---|---|
| `--file` / `--report` | `locale/<lang>.json` | input and report path |
| `--model` | google/gemma-4-26b-a4b-qat | reviewer(s), comma-separated |
| `--translated-by` | — | marks a matching reviewer as self-review |
| `--min-score` / `--flag-mode` | 3 / any | flag threshold and how reviewers combine |
| `--only-keys FILE` | — | review just these keys |
| `--full-review` | off | re-review everything instead of reusing unchanged |
| `--skip-model` | off | mechanical checks only |

Exit codes: `0` clean, `1` issues found, **`2` incomplete review** — a run that scored
nothing must never look like a pass.

Reviewers receive `argumentExamples` as `a` alongside `en`/`tr`, so they judge what the
message reads like once substituted rather than a template full of `{0}` holes. The samples
are context only; the prompt states that `tr` must keep its placeholders and must not be
faulted for lacking the sample values.

**The review is incremental**, twice over. Only the messages this run wrote are submitted at
all (`--only-keys`, which orchestrate fills in from the run's scope), and of those, a verdict
is reused when the *same model* already scored the *same key* with a byte-identical
translation. Reuse is per-model, so adding a reviewer actually reviews rather than inheriting
the first one's opinions.

A flagged message outside the run's scope is reported and left alone. The report still holds
a score for every message — narrowing what is *read* would blind `term_consistency_diff`,
whose whole finding is that one message disagrees with the others
([LESSONS §15](LESSONS.md#15-some-defects-are-only-visible-across-messages)).

| run | reviewed | wall |
|---|---|---|
| fresh | 55 | 10.3s |
| nothing changed | 0 (55 reused) | 0.0s |
| one message edited | 1 (54 reused) | 2.1s |

Reviewer choice dominates cost: on 55 messages, **gemma 16.0s vs qwen 56.3s**, against an
8s model swap.

---

## Cross-model repair

A message the reviewer scores at or below `--min-score` is handed back to be *re-translated*,
with the objection attached: `prev` (current translation), `why` (the note) and `hint` (the
suggested wording, treated as one option rather than an instruction). The model may return
`prev` unchanged.

**Roles swap every round**, and the flagger is always the rewriter:

| round | flags | rewrites | judges |
|---|---|---|---|
| 1 | reviewer | reviewer | translator |
| 2 | translator | translator | reviewer |

So no model ever grades its own output. `<lang>.provenance.json` records which model wrote
each message and a model is never handed back its own prose.

This path is driven by **review scores only**. Mechanically-invalid messages never reach it —
they are caught by `check_message` and retried by `translate.py` instead.

---

## Validation

`check_message()` in `translate.py` is shared by the generator and the verifier, so a check
added once covers both. **Errors** block a message from being written; **warnings** are
recorded in the report.

| check | severity | catches |
|---|---|---|
| rendered (needs `argumentExamples`) | error | code corrupted inside a placeholder-bearing span |
| repetition | error | decoding loop (a clause repeated to fill the reply) |
| placeholder count & multiplicity | error | dropped, invented or duplicated `{0}` |
| brace escaping | error | the source doubles every literal brace; `{{ptr,len}}` must stay doubled |
| unescaped brace | error | a lone `{` or `}` the model typed — the compiler reads it as a placeholder |
| code literals | error | translated identifiers, CLI flags, quoted code |
| placeholder quote pairing | error | `'{3}'` shipped as `'{3}` — one quote dropped |
| fullwidth confusables | error | `）：，` inside a code literal; any fullwidth in a non-CJK locale |
| hidden characters | error | zero-width, bidi overrides (Trojan Source), BOM, NBSP |
| newline parity | error | invented or dropped line breaks |
| glossary (heap/stack) | error | terms whose confusion inverts the diagnostic |
| glossary (other terms) | warn | terminology drift |
| jargon (needs glossary `avoid`) | warn | a word the locale set out to remove, still in the prose |
| sentence case (same-language only) | warn | a second sentence starting in lower case |
| stray quotes (same-language only) | warn | `'{3}'` where the English had a bare `{3}` — quotes mean code |
| untranslated | warn | output identical to English |
| length ratio | warn | dropped trailing remedy clause |
| term consistency (corpus-level) | warn | a term left in English here that this locale translates elsewhere |

Model review scores are **not** a quality gate — a meaning-inverting term swap scores 4/5 and
a dropped quote scored 5/5. The mechanical checks are what makes a locale shippable.

Term consistency is the one check that is not part of `check_message`, because its finding is
that a message disagrees with the locale's *other* messages — which no single English/
translation pair can show. `term_consistency_diff()` therefore runs beside `check_message`,
over the whole file, in both the generator and the verifier. Keeping a term in English is
legitimate (ja keeps `sink`, es keeps `heap`), so only the minority rendering is reported.
See [LESSONS §15](LESSONS.md#15-some-defects-are-only-visible-across-messages).

The last three are **driven by the glossary file, not by a list in the code** — `avoid`
supplies the jargon and its plain replacement, `same_language` enables the two English-only
style checks. That keeps a locale's decisions in the file a human reviews, and it means
`check_message` needed no new argument: every caller already passes the glossary. Warnings in
`REPAIRABLE_WARNINGS` (orchestrate.py) are fed back to the model automatically, with the
check's own detail as the objection; the rest are reported only.

`check_message(english, translated, strict_literals, glossary, args)` — **every caller must
pass `glossary` and `args`**, or the glossary and rendered checks are silently skipped.

Before changing any of these, read [LESSONS.md](LESSONS.md): each check encodes a specific
failure, and several obvious-looking simplifications have already been tried and reverted.

---

## en: a locale that is not a language

```bash
python3 orchestrate.py --langs en
```

`en` restates the English diagnostics in plain English, for someone who writes cflat
but has never written a compiler or a library — a high-school or undergraduate reader. It
runs through the same pipeline, the same `check_message`, the same review and cross-repair.
Only the two **prompts** differ, because "is this a faithful translation" is the wrong
question to ask about a rewrite. `SIMPLIFY_LANGS` in `translate.py` is the switch; add a
locale code there and both prompts follow.

What the rewrite keeps and what it drops:

| kept verbatim | replaced with plain wording |
|---|---|
| heap, stack, pointer, function, parameter, argument, type, array, variable, copy, move, allocate, free | callee → "the function you are calling", caller → "the calling code", sink → "a parameter that takes over the value", borrow → "only uses it, and does not free it", decay → "an array turns into a pointer", pointee → "the value the pointer points at", by-value → "a parameter that takes a copy", scope exit → "when the block ends", "undefined" → "is not safe and can crash or corrupt memory" |

Everything a translated locale must not lose, this locale must not lose either: placeholders,
quoted code, and the trailing remedy clause. The register stays terse — it is still a
compiler message, not a tutorial.

**Its glossary is hand-written and committed, not polled.** `glossary.py` refuses
`--langs en` (exit 2): asking a panel for "the established English term for heap"
answers a question nobody asked. `locale/glossary/en.json` carries
`"same_language": true`, which turns a locked term that renders as itself from a tautology
into the check that matters here — `heap` must still say **heap** after the rewrite, and must
not come back as "stack". Only `heap`, `stack` and `pointer` are locked; every other term is
listed under `unresolved` with the plain wording it is *meant* to become, so the file records
the intent rather than silently omitting them.

Two checks read differently for this locale:

- **`untranslated` (warn)** — for a translation it means the model gave up. Here it means the
  English was already plain (`duplicate named argument '{0}'`), and leaving it alone is the
  correct answer. The last run had 5, all of them genuinely already simple.
- **length ratio** — a simplification that runs long is a failure of the brief, not a
  translation artifact. The published file averages 1.07× the English.

Reviewer scores are still not a quality gate (see [LESSONS.md](LESSONS.md)); the reviewer
here flags leftover jargon usefully but also objects to words the brief deliberately keeps.

---

## Incremental updates

A message key is `head20 + "..." + tail20 + hash16` over the normalized English, so **editing
a message produces a new key and retires the old one**. The key set is the entire change
signal:

| class | rule | action |
|---|---|---|
| new | key in source, not in output | translate |
| retired | key in output, not in source | **dropped** |
| unchanged | key in both | reused, no model call |

Keys are never rewritten — they are the compiler's lookup handle.

---

## A second format: VS Code l10n

`vscode_bundle.py` adapts a VS Code extension's strings into the same source doc the pipeline
already translates, and writes the translated files back.

```bash
python3 vscode_bundle.py import --bundle ext/l10n/bundle.l10n.json \
                                --nls    ext/package.nls.json \
                                --out    locale/vscode/source.json
python3 orchestrate.py --langs de,fr,ja --source locale/vscode/source.json \
                       --work-dir locale/vscode/work --out-dir locale/vscode/output
python3 vscode_bundle.py export --source locale/vscode/source.json \
                                --from locale/vscode/output --to ext/l10n --langs de,fr,ja
```

Three things differ from the compiler corpus, and the source doc records the first so every
check reads it correctly:

**Braces.** `@vscode/l10n` substitutes with `/{([^}]+)}/g` and leaves any group it has no
argument for exactly as found. There is no escape: `{{0}}` is not a literal `{0}`, it is
broken output, and `{name}` is as much a placeholder as `{0}`. The importer writes
`"format": "vscode"` and `set_dialect()` switches the tokenizer; the compiler's
doubled-brace rule is `"format": "cflat"`, the default.

**Keys are the English.** A `bundle.l10n.json` key is the message itself, or
`message + "/" + "".join(comment)` when the call site gave a comment. So adding a comment
retires the old key and creates a new one — the string is retranslated, not reused.

**Comments are context.** They ride beside the message as `"c"` in the request, next to the
`"a"` examples. For a three-word UI string they are usually the only thing that disambiguates
it: `{0} spills` translated as spilled liquid until a comment said "register allocation".

Two destinations, which are not the same directory — VS Code reads `bundle.l10n.<locale>.json`
from the `l10n/` dir and `package.nls.<locale>.json` from the extension root. Writing an nls
file into `l10n/` fails silently: the manifest simply stays English. `--nls-to` overrides the
default, which is the parent of `--to`. Locale ids are VS Code's own, so `zh-Hans` ships as
`zh-cn` and `zh-Hant` as `zh-tw`.

---

## Layout

```
locale/
  en-pseudo.json          source of truth (messages + argumentExamples)
  glossary/<lang>.json    locked terminology - commit this
  work/                   staging: partial files, reports, provenance - gitignored
  output/<lang>.json      shippable locale files ONLY - commit this
  vscode/                 the same three, for a VS Code bundle fed in by the adapter
    source.json           written by vscode_bundle.py import
    work/                 gitignored
    output/<lang>.json    committed
```

`work/` is gitignored and regenerated from `en-pseudo.json`. **`output/` is committed**: it is
what ships, a file only lands there after it passes validation, and the diff of a locale is
how a change to a prompt or a check is reviewed — otherwise a pipeline edit that rewrites
every message in seven languages shows up in review as a one-line change to a prompt string.

That makes re-running the pipeline a step whose diff has to be read, not a no-op. Sampling is
not pinned, so re-translating from an empty `work/` produces different prose for messages that
were already fine; a run meant to change one thing should start from the existing `work/`,
where unchanged keys cost nothing and are reused verbatim.

---

## Tuning

The defaults are already tuned for this machine — `--batch 6`, `--concurrency 4`,
`reasoning_effort: "none"`, and `json_schema` response format. Changing them is usually a
regression; the measurements behind each are in [LESSONS.md](LESSONS.md#9-throughput-findings).

---

## Known gaps

- Model-based review scores are **not** a reliable quality gate; treat them as a hint.
- Roughly half of glossary terms go unresolved when models disagree (`decay`, `sink`,
  `pointee`). Those are simply not enforced.
- A message that fails on every phase-2 retry is now recovered by phase 5, which asks the
  other model for exactly the missing keys — it no longer depends on the locale happening to
  have a flagged message for phase 4 to pick it up. If *both* models fail on the same
  message the locale is still blocked from publishing rather than shipped short, which is the
  intended outcome; the summary names the key.
- Style warnings the model cannot fix are published, not blocked — the `style` column counts
  them. On the last run of `en` one survived: a message that uses "variadic" twice and
  came back with only the first occurrence reworded.
- **A colon makes the model treat the words before it as a label to keep.** Russian shipped
  `$(watch) {0} view: кэшировано` while translating *view* in the other three messages that
  use it. It is deterministic across seeds, so a CLEAN run ships it, and it depends on the
  batch: one earlier string in the same batch, `cflat view served from the response cache`,
  makes *cflat view* read as a product term and a later `view:` inherits it - reorder the
  batch so the affected messages come first and the same six translate correctly. Measured and rejected as fixes:
  two promptings (one broke German `Register:` into the verb `Registrieren:`, one made
  Russian worse), partitioning the batch, and two other models (`gemma-4-26b` worse,
  `qwen3.8-27b` identical). Left unfixed rather than papered over; the two Russian strings in
  `locale/vscode/output/ru.json` were repaired by hand with `--feedback` and will regress if
  that locale is ever retranslated cold.
- At least one model ignores `reasoning_effort: "none"` — the glossary panel showed 85%
  reasoning tokens. Check the `reasoning tokens` line in any throughput summary.
