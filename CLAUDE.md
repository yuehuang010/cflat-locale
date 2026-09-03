# cflat-locale

## Branches: only this repo's

Never create, switch, merge, rebase, or delete a branch — or add or remove a worktree — in
any repository other than the one you were invoked in. That holds even when a command here
plainly reaches into another checkout.

`update-locales.sh` writes generated locale files into `../cflat-compiler`, and committing
them there is part of the job. Its *branches* are not: that repo has several worktrees and
in-flight `fix/` branches whose checkouts of `cflat/locales/` are deliberately behind, and
moving one to pick up new translations is the owner's call, not a step in a locale refresh.

Report what you found and stop. "Branch `x` is stale" is useful; deleting it is not.
