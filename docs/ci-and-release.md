# CI/CD and Release Process

## GitHub Actions workflows (`.github/workflows/`)

### `ci.yml`

Runs on push and pull request to `main`, nightly at 05:00 UTC, and on manual
dispatch.

**Fast gate** (every push and PR):

| Job | Command | Gates on |
|-----|---------|----------|
| **Check** | `cargo check --workspace` | compile errors |
| **Format** | `cargo fmt --all -- --check` | any rustfmt diff |
| **Clippy** | `cargo clippy --workspace --all-targets -- -D warnings` | any warning, in any workspace crate and its tests (#506) |
| **Test** | `cargo test --workspace` | any failing test. The job adds swap first, because the generated RRC codecs need the memory |
| **Book** | `scripts/check_book.sh --self-test`, then `scripts/check_book.sh` (`mdbook build docs-book`, mdBook 0.5.4) | a book that does not build or logs an ERROR, no `docs/book/index.html`, a page under `docs-book/src/` that `SUMMARY.md` leaves out, or a committed `docs/book/` (#618) |

**Feature-gated jobs** (every push and PR). A default build compiles none of
these surfaces, so each has its own job that turns the feature on and runs its
tests (and usually clippy). Every feature-gated clippy invocation passes
`-- -D warnings` too, so a lint behind a feature fails its job just as one in
the default build fails **Clippy** (#554):

| Job | Feature(s) | Crates |
|-----|------------|--------|
| Event bus | `event-bus` | `nextgsim-common`, `nextgsim-gnb` (with `6g`), `nextgsim-ue` |
| Model registry | `model-registry` | `nextgsim-ai`, `nextgsim-nwdaf`, `nextgsim-semantic` |
| UUAA-MM | `uuaa-mm` | `nextgsim-ue` |
| 6G crates | `6g` | `nextgsim-gnb` |
| DRB PDCP | `drb-pdcp` | `nextgsim-pdcp`, `nextgsim-gnb`, `nextgsim-ue`, the end-to-end test |
| LTE eNB kernel SCTP | `kernel-sctp` (installs libsctp) | `nextgsim-enb` |
| UP security | `up-security` | `nextgsim-pdcp`, `nextgsim-gnb`, `nextgsim-ue`, the end-to-end test |
| SDAP data plane | `sdap-dataplane` | `nextgsim-pdcp`, `nextgsim-gtp`, `nextgsim-gnb`, `nextgsim-ue` |
| Sidelink facade | `sidelink` | `nextgsim-ue` |
| AS security | config-gated (`as_security_enabled`) | `nextgsim-pdcp`, `nextgsim-ue`, `nextgsim-gnb` |
| Sidelink ranging | `sidelink` | `ranging_report_e2e`, `nextgsim-ue` |
| Sidelink PC5 procedures | `sidelink` | `sidelink_pc5_e2e`, `nextgsim-ue`, `nextgsim-rrc`, `nextgsim-rlc` (SRAP) |
| Post-quantum crypto | `pqc` | `nextgsim-crypto`, including the FIPS 203/204 known-answer tests |

**Heavy jobs** (nightly and manual dispatch only):

| Job | What it does |
|-----|--------------|
| **Docker Build** | Builds `nr-gnb`, `nr-ue`, `lte-enb` (with `kernel-sctp`) and `lte-ue`, pre-pulls the images' base images with a retry (#448), then builds the four images `nextgsim/nr-gnb`, `nextgsim/nr-ue`, `nextgsim/lte-enb`, `nextgsim/lte-ue` once each, and checks each exists |
| **Interop E2E** | Checks out nextgcore `main`, builds both workspaces with nextgcore's builder, starts the 5GC, and registers a real UE through this repo's gNB over N2 |

The nightly runs an hour after nextgcore's (04:00 UTC), so it tests a
nextgcore commit that its own nightly has just validated. nextgcore's nightly
in turn builds this repo's `main` and runs the deeper cross-repo suite: the
data-plane ping, the UE-flow gate (paging, idle uplink, de-registration,
network-triggered re-registration) and the EPC stage (LTE attach and ping). See
[nextgcore-integration.md](nextgcore-integration.md#nightly-ue-flow-gate-and-the-epc-stage).

### `pages.yml`

Builds the docs site and deploys it to GitHub Pages. It runs when a release is
published (`on: release: [published]`) and by hand (`workflow_dispatch`), not
on every docs push. A run builds and publishes the commit it checks out: the
release's tag when a release starts it, and the branch or tag picked in **Use
workflow from** when it is run by hand.

The `github-pages` environment decides which runs may deploy (**Settings >
Environments > github-pages > Deployment branches and tags**). It allows the
`main` branch and tags matching `[0-9]*.[0-9]*.[0-9]*`. That covers every
version `release.yml` accepts, such as `0.2.0`, `1.10.3` and `0.2.0-rc1`; a tag
such as `v0.2.0` does not match. A run from any other branch or tag builds,
and then the environment refuses its `deploy` job. The tag rule was added in
December 2026; before it, a run on a tag was refused too, as the 0.1.0
release's run was.

How a release's docs reach the site:
- **A release a person publishes** (on the Releases page, or with `gh release
  create` and their own token) starts `pages.yml` on the release's tag, which
  deploys the docs of exactly the tagged commit.
- **A release that `release.yml` creates does not start it:** that release is
  made with the workflow's `GITHUB_TOKEN`, and what that token does starts no
  other workflow (a GitHub Actions rule). So after a release, run `pages.yml`
  by hand from the Actions tab. Pick the release tag in **Use workflow from**
  to publish exactly that release's docs, whatever has merged since; `main`,
  the default, publishes `main`.

A run by hand from a tag made before #618 runs that tag's own `pages.yml`, which
builds nothing and uploads `docs/` as it was committed at the tag. `0.0.1` and
`0.1.0` predate the mdBook, so a run from either publishes a site with no
`/book/` at all, until `pages.yml` runs again from `main` or a later release tag.

The build installs mdBook **0.5.4**
(`cargo install mdbook --version 0.5.4 --locked`, the version nextgcore's
`pages.yml` pins) and runs `scripts/check_book.sh`, the same checks as the
**Book** job: it builds the book into `docs/book/`, and fails on an mdBook
error or ERROR line, a missing `docs/book/index.html`, or a page that
`SUMMARY.md` leaves out. The site is everything committed under `docs/` plus
that book, served under `/book/`, from the commit the run checks out.
`docs/book/` is a build output and is not committed (#618): the committed copy
was published as it was, and went stale between rebuilds by hand. To preview
the book locally, install the same version and run `mdbook serve docs-book`.

### `release.yml`

Dispatched by hand to cut a release; a pushed version tag, or a dispatch with
`publish_only`, only publishes images (see [Docker Hub images](#docker-hub-images)). It releases this repo as a commit
pair that nextgcore's cross-repo E2E validated:

| Input | Meaning |
|-------|---------|
| `version` | Version to release this repo as: `X.Y.Z`, for example `0.2.0` (no `v`, no pre-release suffix, no leading zeros). Independent of nextgcore's |
| `validated_run_id` | The id of a green nextgcore `ci.yml` run on `main` whose `validated-pair.json` authorises the release: the nightly, or a run dispatched on `main` |
| `paired_version` | The nextgcore version released alongside, `X.Y.Z`, recorded in the tag message |
| `dry_run` | Validate and print everything without committing, tagging or publishing (default `true`) |
| `publish_only` | Release nothing, and publish the Docker Hub images of the existing tag `version` (default `false`; nextgcore #2367). `validated_run_id` and `paired_version` are not read; the form still asks for them. See [If a release run fails after its push](#if-a-release-run-fails-after-its-push) |

It refuses a tag that already exists, fetches the manifest from that nextgcore
run, generates the release notes from `git log <previous release>..<sha>`
grouped by commit prefix, bumps the version (below),
then commits, tags, pushes and runs `gh release create`.

**The version bump (#820)** is `.github/bump-release-version.sh X.Y.Z`. It sets
`[workspace.package] version` in `Cargo.toml` and the version of every crate
that inherits it in `Cargo.lock`, so that `--locked` builds of the release work.
It edits version lines only: no dependency is updated, and it stops if the lock
was stale before the bump. The step then has cargo read the lock with
`--locked`, and stops if any other tracked file changed. A dry run does all of
this and commits nothing.

**Releases are cut from `main` only (nextgcore #2365).** Dispatch `release.yml`
on `main` (`gh workflow run release.yml --ref main ...`, or "Use workflow from:
main" on the Actions page); on any other branch or tag the release job's first
step refuses a release, and the publish gate refuses a `publish_only` dispatch.
Both checks are in the copy of `release.yml` that the dispatched ref carries,
so a branch cut before this rule, or one whose copy was edited, is not
refused: the rule guards against a mistake, it is not access control. What
does hold is who may dispatch workflows and push, and a tag ruleset (see
[Docker Hub images](#docker-hub-images)). The pair must come from a
nextgcore `ci.yml` run on `main`: the scheduled nightly, or a run dispatched on
`main`. The workflow asks GitHub, not the manifest, about that run, before it
fetches the manifest: it must be a run of `ci.yml`, of event `schedule` or
`workflow_dispatch`, on nextgcore's `main`, finished with conclusion `success`.
A run dispatched on another branch also writes a manifest, and is refused.
The manifest records the branch each repository's commit was taken from
(`nextgcore_ref`, `nextgsim_ref`); each repository's `release.yml` checks its
own is `main`, and the manifest's `nextgcore_sha` must be the commit the run
ran on. A manifest written before this rule has no `nextgsim_ref`: release
from a newer run. Only `validated-pair.json` is taken out of the artifact. A
release from a maintenance branch is not supported.

**The inputs are checked before anything else (nextgcore #2400)**, dry run or
not: `version` and `paired_version` must be `X.Y.Z` (each number without a
leading zero, as Cargo requires of the version the bump writes), and
`validated_run_id` digits. A refusal does not print the value. The inputs
reach the scripts as environment variables, never pasted into the script
text, so a value with a quote or a `$( )` in it is refused rather than run.

One run per version at a time: runs of `release.yml` for the same version (a
release, a `publish_only` dispatch, a tag push) wait for each other rather
than overlap. GitHub keeps one waiting run per version; a later dispatch
replaces a waiting one.

The previous release is the highest `X.Y.Z` tag in the history of the
validated commit (nextgcore #2364). A pre-release tag such as `0.2.0-rc.1` is
not one, and neither is a tag on another branch that the validated commit does
not contain. With no `X.Y.Z` tag in its history the run stops.

**It releases the validated commit and nothing after it (nextgcore #2350).**
The bump is committed on the commit the run checks out: the one `main` was at
when the run was triggered. A re-run from the Actions page keeps that commit; a
new dispatch takes `main`'s tip again. That commit must be
exactly the nextgsim commit the manifest names. Otherwise the run fails in
`Validate the manifest and resolve the pair`, dry run or not. When the branch
has moved past the validated commit, the log lists the commits the E2E never
ran. The tag is therefore the validated commit plus the version bump. To
release a `main` that has moved, dispatch nextgcore's `ci.yml` again and use
the new run's id. There is one exception: when the only commit past the
validated one is the bump an earlier release run pushed before it failed, the
step says so, and a new CI run is not the way out; see
[If a release run fails after its push](#if-a-release-run-fails-after-its-push).
The step knows that bump by what it changes (nextgcore #2372): its subject is
`chore(release): nextgsim ...`, its parent is the validated commit, no tag
points at it, and the version bump made again on the validated commit gives
exactly its tree. A commit that changes anything more, whatever its subject, gets
the ordinary refusal.
A commit that lands on the branch while the release runs makes its push fail
(it is no longer a fast-forward), before the tag is pushed.

The same step checks the manifest's fields before it uses them: each sha must
be 40 lowercase hex characters, so a branch name, `HEAD` or an abbreviated sha
is refused, and `run_url` must be the URL of a nextgcore run, as nextgcore's
`ci.yml` writes it. `ci.yml`'s `Release image list` job runs the step against
throwaway repositories on every push and PR
(`.github/test-release-validated-commit.sh`), and the other steps the same
way (`.github/test-release-steps.sh`): the dispatch and input checks, the
validating-run check, the manifest fetch, the release notes, the version bump and its
commit, the publish gate and `latest`.

### Docker Hub images

`release.yml` publishes every image in `docker/release-images.json` to Docker
Hub (nextgcore #420):

| Image | Built from | Binary |
|-------|------------|--------|
| `nextgsim-nr-gnb` | `Dockerfile.gnb-local` | `nr-gnb`, with `kernel-sctp` |
| `nextgsim-nr-ue` | `Dockerfile.ue-local` | `nr-ue`, plus `nr-cli` (`nr-ue-deregister` needs it) |
| `nextgsim-lte-enb` | `Dockerfile.enb-local` | `lte-enb`, with `kernel-sctp` |
| `nextgsim-lte-ue` | `Dockerfile.lte-ue-local`, stage `release` | `lte-ue` |

The binaries are built in `rust:1.95.0-bookworm`, matching the images' Debian
bookworm base, with the features nextgcore's `Dockerfile.builder` uses for the
validated E2E. The base images (`debian:bookworm-slim`, and `rust:1.95.0-bookworm` for the
build) and every action in `release.yml` are pinned by digest or commit SHA, with the tag in a
comment. To bump a base image, run `docker buildx imagetools inspect <tag>` and replace the
digest.

No published image carries a subscriber key. The gNB and UE images bake no config. The eNB
image bakes `config/enb.yaml`, which holds no secret. The LTE UE image is the `release` stage of
`Dockerfile.lte-ue-local`, without `config/lte-ue.yaml`, whose K/OPc are public test values.
Mount your own config at `/etc/nextgsim/lte-ue.yaml`, for example
`-v ./lte-ue.yaml:/etc/nextgsim/lte-ue.yaml:ro`. The default target, which local and E2E
builds use, still bakes the test config. The `Release image list` check fails if a published
stage COPYs a config holding `key`, `op` or `opc`. The published names replace the local names `nextgsim/nr-gnb`,
`nextgsim-gnb` and so on. nextgcore publishes the core images the same way.

**Transient registry failures (#448).** Only the steps that are safe to repeat are retried, by
`docker/retry.sh`: 5 attempts, with 5, 10, 20 and 40 s waits between them. When every attempt
fails, the step fails with the command's own exit status.

| Step | Retried | Why |
|------|---------|-----|
| Docker Build: pre-pull every `FROM` base of the four Dockerfiles (`docker/pull-base-images.sh`) | yes | A pull has no side effect. A digest-pinned base then resolves from the local store, so the build makes no registry round trip for it |
| Docker Build: the four `docker build`s | no | A genuine build error fails on the first attempt |
| Interop E2E (#449): pre-pull the `FROM` bases of nextgcore's `Dockerfile.builder` and `Dockerfile.core` and this repo's `Dockerfile.gnb-local`/`Dockerfile.ue-local`, `docker compose pull mongodb`, and `docker pull ubuntu:24.04` | yes | Pulls only. All four bases are digest-pinned, so the builds resolve them locally; `compose up` and `docker run` then find their images locally |
| Interop E2E: its `docker build`s, `compose up`s and `docker run`s | no | A genuine failure fails on the first attempt |
| `publish-binaries`: pull the `rust` toolchain image | yes | `docker run` then finds it locally |
| `publish-images`: warm build (same file, target and context, no output) | yes | It tags, loads and pushes nothing. It fills the docker-container builder's cache, which a `docker pull` cannot reach because that builder has its own store |
| `publish-images`: the build-push-action push | **no** | A partial push can leave blobs or the tag behind, and a re-run could publish the tag twice from a rebuilt image. A failed leg fails, `latest` does not move, and you re-run the failed job yourself |
| `publish-latest`: `imagetools create` | **no** | It is a registry write |

A deterministic build error in the warm step is still retried, so it costs about five builds
plus 75 s before the leg fails. That is accepted: a dispatched release builds the commit the
nightly has already built, plus the version bump. Only a hand-pushed tag has no such guarantee.

**Trigger: a version tag only.** Publishing runs for:
- a pushed tag `X.Y.Z` or `X.Y.Z-<pre>`;
- the tag a dispatched `release.yml` run with `dry_run: false` has just
  created. That tag is pushed with `GITHUB_TOKEN`, which starts no workflow, so
  the same run publishes it;
- an existing tag, named as `version` in a dispatch with `publish_only`
  (nextgcore #2367), on `main` (nextgcore #2365). With `dry_run: true` as well,
  `publish-gate` makes all its checks, writes what it would publish to the
  summary, and the publish jobs are skipped. With `dry_run: false` it
  publishes, after the same checks as a push of that tag. The jobs that run
  are `main`'s copy of `release.yml`, where a pushed tag runs its own copy. A
  tag that does not exist fails the gate's checkout.

Nothing is pushed from a PR, a branch, the nightly or a dry run. The tagged commit must also be on
`main` (`publish-gate` checks its ancestry and fails otherwise), so only reviewed code is
published. A release tag (`X.Y.Z`) must be on the version-bump commit `release.yml` creates
for that version (#679): its subject is `chore(release): nextgsim X.Y.Z`, and its message
names the paired nextgcore commit. A hand-pushed release tag on any other commit, another
version's bump commit included, fails the gate. A pre-release tag may be hand-pushed, as a
rehearsal. Recommended: a tag ruleset (Settings, Rules, Rulesets) that restricts who may create
or move `[0-9]*` tags, since any writer can otherwise push one.

**Setup.** Repository settings, Secrets and variables, Actions:

| Name | Kind | Value |
|------|------|-------|
| `DOCKERHUB_USERNAME` | secret | the Docker Hub account that pushes |
| `DOCKERHUB_TOKEN` | secret | a Docker Hub access token with Read & Write scope, not the password |
| `DOCKERHUB_NAMESPACE` | variable (optional) | the Docker Hub organisation. Without it, images go under `DOCKERHUB_USERNAME` |

Credentials live only in these secrets, never in a file. If either secret is
missing, the `publish-gate` job prints a "Docker Hub publish skipped" notice and
the publish jobs are skipped. The release itself still succeeds. To publish a
release made before the secrets existed, add them and re-run that run's
`Docker Hub publish gate` job. GitHub re-runs its dependent jobs with it. When
that run can no longer be re-run, dispatch `release.yml` with `publish_only`
instead.

**What is pushed.** Each image is `<namespace>/<image>:<version>`, built from
the tagged commit: the commit the gate checked, by its sha, so a tag moved
while the run builds is not followed. After every versioned push has succeeded,
`<namespace>/<image>:latest` is moved to it, when the version is the highest
`X.Y.Z` tag on `main` (nextgcore #2399, by version order: `0.10.0` is above
`0.9.0`). Publishing an older release again pushes its versioned images and
leaves `latest` where it is; the gate says so in a notice. A pre-release never
moves `latest`.

If moving `latest` fails part-way, the job names the images already moved,
marks `latest` as PARTIAL in the summary, and fails (#679). Re-running the job
completes it; the versioned tags are already pushed. The job decides again,
when it runs, whether the version is still the highest release on `main`
(nextgcore #2399): a re-run after a higher release, or a run that finishes
after a higher release's, leaves `latest` alone and says so. One move of
`latest` runs at a time; GitHub keeps only the newest one waiting, so when
three releases' moves overlap, the middle one is cancelled: re-run it, and it
decides again.

**First publish.** A pushed image name is public and cannot be cleanly
withdrawn, so prove the setup first. Point `DOCKERHUB_NAMESPACE` at a private
namespace and push a pre-release tag such as `0.2.0-rc.1`. Check the images,
then set the variable to the public organisation. The rehearsal tag does not
shorten the release notes: they start at the previous `X.Y.Z` tag.

**The list cannot silently go stale.** `ci.yml`'s `Release image list` job runs
`docker/check-release-images.sh` on every push and PR. It fails when any of
these is in neither the manifest's `images` nor its `excluded` list (which gives
a reason for each entry):
- a cargo `[[bin]]` target;
- a tracked `Dockerfile*`;
- a `nextgsim` image a compose file or k8s manifest references.

The Open5GS exit-gate images (`docker/exit-gate/`) and the `nr-loadtest` tool
are excluded, with their reasons.

## Local pre-push gate (mirror of the fast gate)

```bash
cargo fmt --all -- --check
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Add the feature jobs that touch your change, for example
`cargo test -p nextgsim-ue --features sidelink`. The full data-plane E2E runs
from the nextgcore repo: `cd ../nextgcore/docker/rust && ./e2e.sh`.

## Cutting a release

1. Promote `## [Unreleased]` in `CHANGELOG.md` to a dated `## [X.Y.Z]` section
   and merge that. `release.yml` does not edit the CHANGELOG. This comes first:
   `release.yml` releases only the commit nextgcore's CI validated, so
   everything the release contains must be on `main` before that run.
2. A green nightly (or a `ci.yml` dispatch on `main`) in nextgcore whose
   `validated-pair.json` names the tip of this repo's `main` as `nextgsim_sha`.
   A run on any other nextgcore branch cannot authorise a release (nextgcore
   #2365).
   Merge nothing here until the release is cut: if `main` moves, `release.yml`
   refuses and you need a new nextgcore run.
3. Run `release.yml` on `main` with `dry_run: true` and read the output:

   ```bash
   gh workflow run release.yml --ref main -f version=X.Y.Z -f validated_run_id=<run id> \
     -f paired_version=<nextgcore X.Y.Z> -f dry_run=true
   ```

   Then dispatch it again with `-f dry_run=false` (a new dispatch, not
   **Re-run** on the dry run, which would repeat the dry run). It bumps the version, tags `X.Y.Z` and
   publishes the GitHub release.
   With the Docker Hub secrets set, the same run then pushes the images
   ([Docker Hub images](#docker-hub-images)).
4. Run `pages.yml` by hand to publish the docs site for the release. The
   release does not start it: `release.yml` creates it with the workflow's
   `GITHUB_TOKEN`, and that starts no other workflow.

### If a release run fails after its push

A dry run writes nothing, and so does a run that fails before the last step. The last step,
`Commit, tag and publish`, writes in this order: the bump commit to the branch, the tag, the
GitHub release. The image jobs start only after it has succeeded. Where it stopped decides what
to do. Below, `X.Y.Z` is the version; the commands run in a clone of this repository.

| The step failed | What exists | A new dispatch of `release.yml` says |
|-----------------|-------------|--------------------------------------|
| in the branch push (`main` moved during the run) | nothing | what any dispatch says: it releases if `main` is still at the validated commit |
| after the branch push, in the tag push | the bump commit on `main` | `Validate the manifest and resolve the pair` refuses: `main` is at "the version-bump commit an earlier run of this workflow pushed" |
| after the tag push, in `gh release create` | the bump commit and the tag | `Refuse to re-release an existing tag`: "tag X.Y.Z already exists". A dispatch with `publish_only` publishes the tag's images |

In the last two cases no dispatch finishes the release, and neither does **Re-run** on the
failed run: a re-run starts again from the commit the run was dispatched on, so it stops at the
existing tag, or makes a second bump commit that the branch push rejects. A new `ci.yml` run in
nextgcore does not help either: it would validate the bump commit, and a release of the same
version from it has nothing left to commit. A dispatch with `publish_only` publishes the images
of an existing tag, and nothing else.

**The bump commit is on `main` and has no tag.** There are two ways out, and which one to take
is the maintainers' decision:

- *Finish the release by hand.* Check that `main` is still at the bump commit, tag it as the
  workflow would have, and push the tag:

  ```bash
  git fetch origin
  git log -1 --format='%H %s' origin/main      # chore(release): nextgsim X.Y.Z
  git diff origin/main~1 origin/main           # only version lines, in the files below
  git tag -a X.Y.Z -m "nextgsim X.Y.Z (paired with nextgcore <paired_version>)" origin/main
  git push origin refs/tags/X.Y.Z
  ```

  Read the whole diff, not only the file names. The bump changes `Cargo.toml` and
  `Cargo.lock`, one version line at a time. A commit that changes anything else, a dependency
  for example, is not the workflow's bump: its tag would release a change no CI run validated.

  A tag pushed by a person starts `release.yml` on that tag, and that run publishes the images
  ([Docker Hub images](#docker-hub-images)). Its gate accepts the tag
  because the commit is on `main` and is the bump commit for that version. Then create the
  GitHub release as below.
- *Undo the bump and start again.* Revert the bump commit on `main` through a pull request, get
  a green `ci.yml` run in nextgcore on the new tip, and release with that run's id. Nothing is
  tagged by hand; the price is one more CI run, and a bump and its revert in the history and
  in the release notes.

If a commit has landed on `main` on top of the untagged bump, the step no longer recognises the
bump and gives the ordinary advice (nextgcore #2372). Following it does not finish the release:
a run for the same version stops in `Bump the workspace version`: "already declares X.Y.Z".
`main` is no longer at the bump commit, so take the second way out: revert the bump, then a new
nextgcore `ci.yml` run.

**The tag is there, the GitHub release is not.** Create the release with the notes the failed
run generated. Its `Generate release notes` step printed them in its log, after the line
`generated N lines of notes`; save them as `notes.md`, then:

```bash
gh release create X.Y.Z --title "nextgsim X.Y.Z" --notes-file notes.md
```

A release published by a person starts `pages.yml`, unlike one published by the workflow; look
in the Actions tab, and run `pages.yml` by hand if it did not start.

When the workflow itself pushed the tag, the images are still missing: the image jobs of the
failed run were skipped, and a tag pushed with the workflow's token starts no run. Publish them
with a dispatch of `release.yml` that names the tag and sets `publish_only` (nextgcore #2367).
The tag is not deleted or pushed again. First a dry run: with `dry_run=true`, `publish-gate`
makes all its checks and writes to the job summary what it would publish.

```bash
gh workflow run release.yml --ref main -f version=X.Y.Z -f publish_only=true -f dry_run=true \
  -f validated_run_id=<the failed run's> -f paired_version=<the failed run's>
```

Read the summary, then run the same command again with `-f dry_run=false` in place of
`-f dry_run=true`: that run publishes. Dispatch it on `main` (`--ref main`): on any other branch
the gate refuses (nextgcore #2365).

The gate checks the tag as it checks a pushed one: its commit must be on `main`, and a release
tag's commit must be its own bump commit, whose message names the paired nextgcore commit. A
`publish_only` run does not read `validated_run_id` or `paired_version`; the form asks for them
all the same, so give the failed run's values. Publishing a version again pushes its images
again, and moves `latest` to it only if it is the highest release on `main` (nextgcore #2399).

> Keep the honest framing: matched-sim validated (not real-peer, not
> certified); the 6G crates are research prototypes, disabled by default.
