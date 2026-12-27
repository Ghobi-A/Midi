# Security

## Supported versions

There is no published release yet. Fixes go to the `main` branch. After the first release,
the latest version will be supported.

## Report a problem

Please do not put details of a vulnerability in a public issue.

Use **Report a vulnerability** on the repository's
[Security tab](https://github.com/Ghobi-A/Midi/security). If that button is missing, open
an issue that says only that you have a security report, and the maintainer will arrange a
private way to send it.

Include what an attacker could do, and the steps to reproduce it. This is a spare-time
project, so there is no guaranteed response time. You will be credited unless you ask not
to be.

## Where to look

- **Untrusted MIDI files** in `midi_parser.py`, which uses `mido`
- **Saved models.** N-grams are JSON. Transformers load with `weights_only=True`. A way to
  run code by loading either is a vulnerability
- **Archives** unpacked by `scripts/fetch_midi_corpora.py`
- **Model paths typed into the Streamlit app**, which must stay inside the allowed folder
- **The MCP server**, which should not reach files or the network

Using a great deal of memory or time on a deliberately huge input is a bug. Report it in
the open. If you host the app for others, set your own limits on upload size and run time.
