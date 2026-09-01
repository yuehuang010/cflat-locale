#!/usr/bin/env python3
"""Adapt VS Code l10n files to the source doc the pipeline translates, and back.

    python3 vscode_bundle.py import --bundle ext/l10n/bundle.l10n.json \
                                    --out locale/vscode.source.json
    python3 orchestrate.py --langs de,fr,ja --source locale/vscode.source.json
    python3 vscode_bundle.py export --source locale/vscode.source.json \
                                    --to ext/l10n --langs de,fr,ja

Two file shapes, both flat maps whose values are either a string or
{"message": ..., "comment": [...]}:

  bundle.l10n.json    strings passed to vscode.l10n.t(). The KEY is the English message
                      itself, or message + "/" + "".join(comment) when the call site gave a
                      comment - so `l10n.t({message: 'with comment', comment: ['ctx']})`
                      keys as "with comment/ctx" while its message is "with comment". The
                      key is an identifier, never translated; the message is the text.
  package.nls.json    manifest strings, referenced from package.json as %key%. Keys are
                      hand-written ids, values are static - no placeholders.

Translated files are `bundle.l10n.<locale>.json` / `package.nls.<locale>.json`, whose values
are plain strings: the comments exist for translators and have no place in the output.

Braces here are NOT the compiler's. @vscode/l10n substitutes with /{([^}]+)}/g and leaves any
group it has no argument for exactly as found, so there is no escape and no doubling - the
source doc records `"format": "vscode"` and every check reads braces that way.
"""

import argparse
import json
import os
import sys

# VS Code's own locale ids, which are not the compiler's. Anything not listed is lower-cased,
# which is right for the plain ones (de, fr, ja, ko, ru) and wrong loudly rather than quietly
# for anything exotic.
VSCODE_LOCALE = {
    "zh-Hans": "zh-cn",
    "zh-Hant": "zh-tw",
    "pt-BR": "pt-br",
}


def vscode_locale(lang):
    return VSCODE_LOCALE.get(lang, lang.lower())


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, doc):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")


def split_entry(value):
    """A bundle value is either the message, or {message, comment} - return both."""
    if isinstance(value, str):
        return value, None
    if isinstance(value, dict) and isinstance(value.get("message"), str):
        comment = value.get("comment")
        if isinstance(comment, str):
            comment = [comment]
        return value["message"], list(comment) if comment else None
    raise ValueError("unexpected entry %r - expected a string or {message, comment}" % (value,))


def load_bundle(path):
    """Read one l10n file into (messages, comments), rejecting anything that is not flat."""
    doc = read_json(path)
    if not isinstance(doc, dict):
        raise ValueError("%s: expected an object at the top level" % path)
    messages, comments = {}, {}
    for key, value in doc.items():
        message, comment = split_entry(value)
        messages[key] = message
        if comment:
            comments[key] = comment
    return messages, comments


def cmd_import(args):
    sources = [("bundle", p) for p in args.bundle] + [("nls", p) for p in args.nls]
    if not sources:
        sys.exit("nothing to import: pass --bundle and/or --nls")

    messages, comments, origin = {}, {}, []
    for kind, path in sources:
        got, notes = load_bundle(path)
        # Two files can legitimately hold the same key (the same English string used in the
        # manifest and in code). Silently keeping one would translate the other away.
        clash = set(got) & set(messages)
        if clash:
            sys.exit("%s: %d key(s) already imported from another file, e.g. %r"
                     % (path, len(clash), sorted(clash)[0]))
        messages.update(got)
        comments.update(notes)
        origin.append({"kind": kind, "path": os.path.abspath(path), "messages": len(got)})
        print("%-8s %-60s %4d message(s), %d with comments"
              % (kind, os.path.basename(path), len(got), len(notes)))

    doc = {
        "locale": "en",
        "format": "vscode",
        "origin": origin,
        "messages": messages,
        "comments": comments,
    }
    write_json(args.out, doc)
    print("\nwrote %s (%d messages, %d comments)" % (args.out, len(messages), len(comments)))
    print("next: python3 orchestrate.py --langs <langs> --source %s" % args.out)


def cmd_export(args):
    src = read_json(args.source)
    messages = src["messages"]
    if (src.get("format") or "cflat") != "vscode":
        sys.exit("%s is not a VS Code source doc (format=%r)" % (args.source, src.get("format")))

    # One output file per origin file, so a bundle and an nls import do not merge on the way
    # out. Keys are partitioned by which file they came from.
    partitions = []
    for entry in src.get("origin") or []:
        keys, _ = load_bundle(entry["path"])
        partitions.append((entry["kind"], set(keys)))
    if not partitions:
        partitions = [("bundle", set(messages))]

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    for lang in langs:
        path = os.path.join(args.frm, "%s.json" % lang)
        if not os.path.exists(path):
            print("!! %-8s no translation at %s" % (lang, path))
            continue
        translated = read_json(path)["messages"]
        missing = [k for k in messages if k not in translated]
        for kind, keys in partitions:
            out = {k: translated[k] for k in messages if k in keys and k in translated}
            # The two kinds do NOT live together: VS Code reads bundle.l10n.<locale>.json
            # from the l10n directory and package.nls.<locale>.json from the extension root,
            # beside package.json. Writing an nls file into l10n/ produces no error anywhere -
            # the manifest simply stays English.
            if kind == "bundle":
                name, directory = "bundle.l10n.%s.json", args.to
            else:
                name, directory = "package.nls.%s.json", args.nls_to
            out_path = os.path.join(directory, name % vscode_locale(lang))
            write_json(out_path, out)
            print("%-8s -> %-40s %4d/%d message(s)"
                  % (lang, os.path.relpath(out_path), len(out), len(keys)))
        if missing:
            # Not fatal: VS Code falls back to the English source string for a key the bundle
            # does not carry, so a partial bundle ships and degrades one message at a time.
            print("   %s: %d untranslated key(s) omitted - VS Code falls back to English"
                  % (lang, len(missing)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    imp = sub.add_parser("import", help="VS Code l10n files -> pipeline source doc")
    imp.add_argument("--bundle", action="append", default=[],
                     help="path to bundle.l10n.json (repeatable)")
    imp.add_argument("--nls", action="append", default=[],
                     help="path to package.nls.json (repeatable)")
    imp.add_argument("--out", required=True, help="source doc to write")
    imp.set_defaults(func=cmd_import)

    exp = sub.add_parser("export", help="translated locales -> VS Code l10n files")
    exp.add_argument("--source", required=True, help="the source doc used for the run")
    exp.add_argument("--from", dest="frm", default=os.path.join("locale", "output"),
                     help="directory holding <lang>.json (default locale/output)")
    exp.add_argument("--to", required=True, help="the extension's l10n directory")
    exp.add_argument("--nls-to", dest="nls_to",
                     help="where package.nls.<locale>.json goes: the extension root "
                          "(default: the parent of --to)")
    exp.add_argument("--langs", required=True, help="comma-separated locale codes to write")
    exp.set_defaults(func=cmd_export)

    args = ap.parse_args()
    if args.cmd == "export" and not args.nls_to:
        args.nls_to = os.path.dirname(os.path.abspath(args.to))
    args.func(args)


if __name__ == "__main__":
    main()
