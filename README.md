# Linux process sandbox, with tests and a benchmark

`src/unmade/confine.py` confines a Linux process with Landlock and seccomp, without privileges, and then becomes the given program.
`src/unmade/sandbox.py` adds time, memory and disk limits. `tests/` attacks both for real. `src/unmade/programs/spin_chain.py` is a physics
benchmark (ground state of a Heisenberg ring) used to test the software on machines with more memory.

Needs Linux 6.2 or later and Python 3.11 or later. No licence has been chosen yet, so all rights are reserved.
