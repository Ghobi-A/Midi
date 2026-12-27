# Open-source readiness report

Date: 2026-12-27. Compares `main` at `a7c8207` with the branch
`release/open-source-readiness`.

**The package is ready for a first release, 0.1.0, once the maintainer has reviewed the
branch and set up PyPI.** Nothing has been published.

**The project does not meet any published Claude for Open Source threshold.** Better
engineering does not change that. Other people using it would.

## Before and after

| | Before | After |
| --- | --- | --- |
| Install | Added top-level packages called `midi`, `mastering`, `separation` and others | One package, `creative_audio_lab` |
| `audio` extra | Could not be installed on Python 3.14, and fell back to old versions on 3.12 | Split up. Every extra resolves on 3.9, 3.12 and 3.14 |
| Command line | Scripts that needed a clone | `creative-audio-lab`, with seven commands |
| Same tune in 12 keys | Counted as 12 pieces and split across train and test | Kept once |
| Several recordings of one work | Split across train and test | Can be grouped, and MAESTRO is grouped automatically |
| N-gram and Transformer scores | Not comparable: the n-gram was not charged for which unseen value occurred | Same notes, same possible values |
| `evaluate` | Ignored the recorded split sizes | Rebuilds the recorded split |
| Stereo mastering | Crashed | Works |
| Tests on Windows | 2 failed | All pass |
| Python versions in CI | 3.9, 3.11, 3.12 on Linux | Adds 3.14 and Windows, types, coverage, wheel tests and a dependency audit |
| Docs | Partly contradicted the code | Commands, Python examples and local links are tested |
| Community files | README and licence | Adds contributing, conduct, security, changelog, citation, roadmap and templates |

The [changelog](../CHANGELOG.md) lists every change that users would notice.

## Test results

Run on Windows 11 on 2026-12-27. The tests came from the source distribution and ran
against the installed wheel, away from the source code.

| Environment | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Core, each of Python 3.9, 3.10, 3.11, 3.12, 3.13 and 3.14 | 338 | 0 | 13 |
| All maintained extras, Python 3.12 | 384 | 0 | 3 |

The core skips are tests for extras that were not installed, and one symlink test that
needs a Windows privilege. In the full environment that symlink test skips, with two that
check behaviour when MidiTok is missing.

| Check | Result |
| --- | --- |
| Ruff | Passed |
| mypy, 58 files, excluding `legacy` | Passed |
| Line coverage, excluding `legacy` | 90%. The commands run as separate processes, which it does not count |
| MCP server over stdio | Passed |
| Streamlit app: load, enter a prompt, generate | No errors |
| Workflow files | Valid with actionlint and the GitHub schema |
| `CITATION.cff` | Valid |
| `pip-audit`, core and maintained extras | One advisory, below |

`pip-audit` reports CVE-2026-137940 in Pillow, which only the Streamlit extra installs. It
is a crash in `ImageMath`, which this project does not use. There was no fixed version on
this date, so the audit job exempts it, with a note to remove the exemption.

The same tests pass on GitHub
([pull request 42](https://github.com/Ghobi-A/Midi/pull/42)): core on Linux with Python
3.9, 3.11, 3.12 and 3.14, core on Windows with 3.12, and the maintained extras on Linux
with 3.12 (385 passed, 2 skipped). The package, type, lint, audit and CodeQL checks pass there too.

**Not tested:** macOS, a GPU, the publish workflow, which runs only for a release, and the
stem separation and upscaling tools, which download large models.

## Installation

- The wheel (142 KB) and source distribution (194 KB) build, and pass
  `twine check --strict`.
- The wheel installs with only `mido` and works from an empty folder on Python 3.9 to 3.14.
- The PyPI name `creative-audio-lab` returned "not found", so it was unclaimed. That does
  not reserve it.
- A search of the files and the full git history found no keys, private paths, media,
  model weights or datasets. The old notebook linked to a film sound clip. It now makes
  its own signal.

## Model evidence

On synthetic data with a known best score, both models land between that score and a
uniform guess, and neither consistently beats the other. The
[model card](MODEL_CARD.md#synthetic-benchmark) has the numbers and what they do and do
not show.

**There is no evidence yet about real music**, and no trained weights are distributed.
Earlier scores calculated before this branch should not be reused, because the
measurement changed.

## Remaining limitations

- Melody models do not see rests or chords.
- Rearrangements of a work are not detected. They have to be listed.
- Key estimation and intake filters have not been checked against real corpora.
- The prompt parser only knows its own keywords.
- The project has one maintainer.
- `legacy` is lightly tested.

## Before the first release

These need the maintainer:

1. Review and merge the branch.
2. Turn on **private vulnerability reporting** in the repository's security settings. It is
   off, and `SECURITY.md` relies on it.
3. Set up the PyPI trusted publisher and the `pypi` environment, following
   [Releasing](RELEASING.md).
4. Close PR 39 if you agree. Its contents are already in `main`.
5. Publish the GitHub release.

## Claude for Open Source eligibility

Checked on 2026-12-27 against the thresholds on the programme page. Meeting one is enough.

| Threshold | This project |
| --- | --- |
| 500 dependent repositories | 0 (GitHub dependency graph) |
| 100 dependent packages | 0 |
| 200,000 monthly downloads | 0. Not published on a registry |
| Maintainer in a recognised foundation | None known |
| 100 pull requests merged into other people's projects in 12 months | 0 public |
| 20 outside contributors with merged pull requests | 0 |
| OpenSSF Criticality Score of 0.4 or more | About 0.23 |

The repository also has no stars or forks. Its other listed contributor is an AI
assistant, which does not count as an outside contributor.

**Criticality Score** was calculated from the project's
[published default weights](https://github.com/ossf/criticality_score/blob/main/config/scorer/original_pike.yml)
and GitHub data. The official program was not run, so treat it as an estimate. Most of
the score comes from the repository's age and recent activity. The missing part is
contributors, organisations and mentions, which only come from real use.

**OpenSSF Scorecard** is a different measure, of security practices. It is not one of the
criteria. It has no public result for this repository and was not run.

The programme also invites applications from maintainers of something the ecosystem
depends on that does not fit the thresholds. There is no evidence yet that anyone depends
on this project, so that argument cannot honestly be made today.

## A realistic path to adoption

1. **Publish 0.1.0.** Nobody can depend on it before that.
2. **Publish one real-corpus result**, with its split, seeds and reports. The careful
   evaluation is the most distinctive part of the project, and this would show it working.
3. **Find a few real users.** Likely groups are people building MIDI features into Python
   or MCP tools, and people teaching symbolic music modelling. Ask what stops them.
4. **Respond to what they hit.** Outside contributions follow from use.
5. **Contribute to the libraries this builds on**, such as `mido` and MidiTok, when you
   find something worth fixing. That is useful whatever happens here.

Look again after six to twelve months, using downloads, dependents and outside issues. The
thresholds are far above what a new library normally reaches in that time.
