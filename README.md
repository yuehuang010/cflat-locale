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
python3 orchestrate.py --langs ja,zh-Hans,zh-Hant,fr,de,es,ru
```

Runs the whole pipeline and leaves shippable files in `locale/output/`. Re-running is cheap:
only messages that are new or retired cost anything, so a no-op run makes zero model calls.

Requires LM Studio serving on `http://localhost:1234` (override with `LMSTUDIO_URL`), the
`lms` CLI on `PATH` for model load/unload, and Python 3.9+ (standard library only).

---

## Pipeline

```
en-pseudo.json ──> glossary panel ──> translate + repair ──> verify ──> cross-repair ──> output/
                   (3 models vote)    (validate, retry)     (score)    (models swap)
```

`orchestrate.py` runs all of it, one model resident at a time. The individual scripts below
are also usable standalone.

### orchestrate.py

```bash
python3 orchestrate.py --langs ja,fr \
    --translator qwen/qwen3.6-27b --reviewer google/gemma-4-26b-a4b-qat
```

| flag | default | effect |
|---|---|---|
| `--langs` | — | comma-separated locale codes |
| `--translator` / `--reviewer` | qwen / gemma | the two models; they must differ |
| `--out-dir` | `locale/output` | publish dir, final locale JSON only |
| `--work-dir` | `locale/work` | staging dir for intermediates |
| `--repair-rounds` | 3 | retry rounds for mechanically-invalid messages |
| `--cross-rounds` | 2 | cross-model repair rounds (see below) |
| `--skip-glossary` / `--skip-verify` / `--skip-cross` | off | skip a phase |
| `--no-swap` | off | never load/unload models |

A locale is copied to `--out-dir` **only after it passes validation**, so a failed run leaves
the previously published file intact. Exit is non-zero if any locale is incomplete, has
mechanical errors, or its review did not run.

Model is the outer loop and language the inner one, so seven languages cost 2 model swaps
rather than 14.

### glossary.py

```bash
python3 glossary.py --langs zh-Hant,fr
```

Three models are independently asked for the established term for 20 concepts. Terms all
three agree on are **locked** and enforced; disagreements are recorded and not enforced.
Writes `locale/glossary/<lang>.json`.

**`orchestrate.py` runs this automatically** for any locale that has no glossary file, so a
fresh clone needs no separate step. If the panel produces nothing the pipeline **stops** —
translating without a glossary is not a degraded run but an unchecked one, since the strict
heap/stack check is skipped and the locale still reports clean. `--skip-glossary` proceeds
anyway and says so.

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

### translate.py

```bash
python3 translate.py --lang ja                        # writes locale/ja.json
python3 translate.py --lang ja --out-dir locale/work  # writes to a staging dir
```

| flag | default | effect |
|---|---|---|
| `--model` | qwen/qwen3.6-27b | LM Studio model id |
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
| `--model` | qwen/qwen3.6-27b | reviewer(s), comma-separated |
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

**The review is incremental.** A verdict is reused when the *same model* already scored the
*same key* with a byte-identical translation. Reuse is per-model, so adding a reviewer
actually reviews rather than inheriting the first one's opinions.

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
| brace escaping | error | `{{0}}` doubling (`{{ptr,len}}` is meaningful in the source) |
| code literals | error | translated identifiers, CLI flags, quoted code |
| placeholder quote pairing | error | `'{3}'` shipped as `'{3}` — one quote dropped |
| fullwidth confusables | error | `）：，` inside a code literal; any fullwidth in a non-CJK locale |
| hidden characters | error | zero-width, bidi overrides (Trojan Source), BOM, NBSP |
| newline parity | error | invented or dropped line breaks |
| glossary (heap/stack) | error | terms whose confusion inverts the diagnostic |
| glossary (other terms) | warn | terminology drift |
| untranslated | warn | output identical to English |
| length ratio | warn | dropped trailing remedy clause |

Model review scores are **not** a quality gate — a meaning-inverting term swap scores 4/5 and
a dropped quote scored 5/5. The mechanical checks are what makes a locale shippable.

`check_message(english, translated, strict_literals, glossary, args)` — **every caller must
pass `glossary` and `args`**, or the glossary and rendered checks are silently skipped.

Before changing any of these, read [LESSONS.md](LESSONS.md): each check encodes a specific
failure, and several obvious-looking simplifications have already been tried and reverted.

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

## Layout

```
locale/
  en-pseudo.json          source of truth (messages + argumentExamples)
  glossary/<lang>.json    locked terminology - commit this
  work/                   staging: partial files, reports, provenance
  output/<lang>.json      shippable locale files ONLY
```

`work/` and `output/` are gitignored; they are regenerated from `en-pseudo.json`.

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
- A message that fails on every phase-2 retry is dropped, and it is only recovered
  incidentally: phase 4 runs `translate.py` under the *other* model, whose todo picks up any
  missing key. That works whenever the locale has at least one flagged message, but a locale
  with a dropped message and nothing flagged never reaches phase 4. It is then blocked from
  publishing rather than shipped short; recover it by hand with `translate.py --feedback`.
- At least one model ignores `reasoning_effort: "none"` — the glossary panel showed 85%
  reasoning tokens. Check the `reasoning tokens` line in any throughput summary.
