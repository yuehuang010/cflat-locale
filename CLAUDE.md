# cflat-locale

## Another repo's history is not yours to write

Never commit in a repository other than the one you were invoked in. Never create, switch,
merge, rebase, or delete a branch there either, or add or remove a worktree.

`update-locales.sh` writes generated locale files into `../cflat-compiler`, and that part is
the job — the script's whole purpose is to land them there. Committing them is not. Finish
the run, say which files changed, and stop; landing them is the owner's call, made against
whatever else is in flight in that repo.

The same goes double for its branches. That repo carries several worktrees and in-flight
`fix/` branches whose checkouts of `cflat/locales/` are deliberately behind, and moving one
to pick up new translations is a decision, not a step in a locale refresh.

Report what you find and stop. "Branch `x` is stale" is useful; deleting it is not.
