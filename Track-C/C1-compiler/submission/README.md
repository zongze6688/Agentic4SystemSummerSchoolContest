# C1 Submission

Command templates:

```bash
compiler/aec-cc input.ptx -O2 -o output.aecbin
disassembler/aec-objdump output.aecbin
agent/run_agent
```

This is a deterministic baseline compiler container for the public PTX files. It
parses PTX-like instructions, records a 128-bit fixed-width code section, and
emits the required header/data/relocation/symbol sections in a JSON `.aecbin`
container that the included objdump can inspect.
