# Releasing

Only the maintainer can publish. Nothing is uploaded until a GitHub release is published.

## Once, before the first release

1. Create a [PyPI](https://pypi.org) account with two-factor authentication.
2. On PyPI, open **Publishing** and add a *pending* trusted publisher:

   | Field | Value |
   | --- | --- |
   | PyPI project name | `creative-audio-lab` |
   | Owner | `Ghobi-A` |
   | Repository name | `Midi` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   There is no token to store. A pending publisher does not reserve the name, so check
   that it is still free.
3. In the GitHub repository, open **Settings → Environments**, create `pypi`, and add
   yourself as a required reviewer. Each upload then waits for your approval.

## Version numbers

The version is in `src/creative_audio_lab/_version.py`. Before 1.0, raise the minor version
(0.2.0) for changes that break the [supported interface](PYTHON_API.md#compatibility), and
the patch version (0.1.1) for everything else.

## Each release

1. Update `_version.py`, `CITATION.cff`, and `CHANGELOG.md`: rename "Unreleased" to the
   version and date. A test checks that the versions agree.
2. Merge to `main` and wait for the checks to pass. They build the package, install the
   wheel in a clean environment, and run the tests against it.
3. To check the files yourself first:

   ```text
   python -m build
   python -m twine check --strict dist/*
   ```

4. On GitHub, draft a release with a new tag such as `v0.1.0`, paste in the changelog
   section, and publish it.
5. Approve the `pypi` deployment when GitHub asks.
6. Confirm it from a new environment:

   ```text
   pip install creative-audio-lab
   creative-audio-lab generate "calm piano"
   ```

For 0.1.0, also change the install instructions in the README.

## If a release is bad

PyPI never lets you replace a file or reuse a version number.

1. On PyPI, **yank** the version. New installs skip it, and people who pinned it keep working.
2. Fix the problem on `main` and release the next patch version.
3. Say what happened in the changelog, and mark the GitHub release.

Delete a version only if it contains something that must not be public. If it contained a
secret, revoke the secret first: copies will already exist.

If the workflow fails before uploading, fix it and run it again. If it fails part way
through uploading, release a new patch version.
