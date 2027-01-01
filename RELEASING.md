# Making a release

A release is a git tag. Pushing the tag `vX.Y.Z` builds the wheel and the source distribution, runs the
tests on the installed files with every supported Python, and waits for the owner's approval before
anything reaches PyPI. The workflow is `.github/workflows/publish.yml`.

**The version is written by hand:** `version` in `pyproject.toml`. It must equal the tag, or the
workflow stops at its first step. (`v1.2.7` was tagged while the file still said 1.2.6, and never
appeared on PyPI. Leave that tag where it is.) Beta versions look like `1.3.0b1`, without a hyphen.

| Line | Branch | Versions |
|---|---|---|
| Patches of the released version | `release-1.2.8`, then `main` | 1.2.8, 1.2.9, ... |
| The LISA Analysis Tools beta | `dev`, then `main` | 1.3.0b1, 1.3.0b2, ..., 1.3.0 |

Both lines are published in the same way. Release from `main`. Once `dev` has been merged there, make
patches of 1.2 on a branch `1.2` that starts at the last 1.2 tag.

## Steps

1. **Set the version** in `pyproject.toml` on the branch to be released, and merge it into `main` by
   pull request. The tests must pass there.
2. **Try the build.** On GitHub: Actions, "Build and publish", "Run workflow". This never publishes, and
   its files carry a version ending in `.post1.dev<run>`.
3. **Push the tag** from an up-to-date `main`: `git tag -a v1.3.0b1 -m "Eryn 1.3.0b1"`, then
   `git push origin v1.3.0b1`.
4. **Approve.** When the tests are green, the job "Publish on PyPI" waits in the run: "Review
   deployments", `pypiconf`. **A version on PyPI can be withdrawn, never replaced.** The tag also starts
   the documentation site, which waits for an approval of its own.
5. **Check** in a new environment: `pip install eryn==1.3.0b1`, then `python tools/smoke.py`.
6. **Write the release page:** `gh release create v1.3.0b1 --verify-tag --prerelease --generate-notes`.
   Leave out `--prerelease` for a final version.
7. **Set the next version** in `pyproject.toml` on `dev`. A patch of 1.2 that `dev` lacks is merged there
   too.

In the LISA Analysis Tools family Eryn comes after GPUBackendTools and before lisaanalysistools. It does
not need GPUBackendTools itself; only the extra `eryn[gpu]` does.

## Setup at PyPI, once

Publishing uses PyPI's trusted publishing: PyPI knows this workflow, and there is no password. Until
that is set up, the last job fails with "Trusted publishing exchange failure" and uploads nothing. On the
page of `eryn` choose Manage, Publishing, and add a GitHub publisher:

> owner `lisa-analysis-tools`, repository `Eryn`, workflow `publish.yml`, environment `pypiconf`

A tag is published by the workflow of the commit that it is on. **Commits without this file still use the
password** `TWINE_PASSWORD` of the environment `pypiconf`, and publish without comparing the versions. So
bring this workflow to `main` before the next 1.2 release, or keep the password until that release is out.
Then delete `TWINE_PASSWORD`, `TWINE_USERNAME` and `TWINE_REPOSITORY` from the environment, and the token
at PyPI. The environment must keep its required reviewer. It should allow tags `v*.*.*` only.

## When a job fails

If it is any job but the last, nothing has been published. Correct the cause, delete the tag
(`git push --delete origin v1.3.0b1`, `git tag -d v1.3.0b1`) and push it again on the new commit. Once
a file has reached PyPI, keep the tag: repeat the last job, which skips the files that are there, or
use the next version if the code has to change.
