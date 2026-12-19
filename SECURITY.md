# Security policy

## Supported versions

Security fixes go into the latest release of jdai-rs and its crates (jdai, jdai-codecs, jdai-mmap, jdai-lzma, jdaiconv) and bindings and into `main`.

## Reporting a vulnerability

Please report vulnerabilities privately, not in a public issue: on GitHub, open
the repository's **Security** tab and choose **Report a vulnerability**
(<https://github.com/NeuroJSON/jdai-rs/security/advisories/new>).

Include what is affected (version or commit), how to reproduce it (a program,
an input file or a test case), and what happens: a crash, a hang, memory use
without bound, wrong output, or anything that reads or writes outside what was
asked for. Inputs and programs are meant to be untrusted: a panic, a stack
overflow or an unbounded allocation on hostile input counts as a vulnerability.

You can expect an answer within a week. Once a fix is released, the advisory is
published with credit to the reporter, unless you prefer otherwise.
