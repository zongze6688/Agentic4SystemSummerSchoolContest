# C1 Compiler Implementation

This directory contains a C1 implementation organized around the contract in `spec.md` and `scoring.md`.

## Entry Points

```bash
compiler/aec-cc input.ptx -O2 -o output.aecbin --report compile_report.json
disassembler/aec-objdump output.aecbin
tools/aec_perf_model output.aecbin
```

The generated `.aecbin` is the C1 raw AEC instruction stream: no header, no data section, no relocation table, and 16 bytes per instruction serialized as four little-endian 32-bit words.

## Implemented Scope

The compiler supports the restricted PTX scalar subset listed in `spec.md`:

- `.visible .entry`, `.param`, `.reg`, labels, and a single kernel body.
- `ld.param.u32/u64/b32/b64`.
- `mov` from registers, immediates, and C1 special registers.
- `add/sub/mul.lo/mad.lo.u32`, `mul.wide.u32`, simplified `add.u64`.
- `and/or/xor/shl/shr`.
- FP32 `add/sub/mul/mad/fma`.
- `setp.{eq,ne,lt,le,gt,ge}.u32`, `bra`, `@%p bra`, `@!%p bra`.
- `ld.global` and `st.global` for `.f32/.u32/.b32`.
- `ret` lowered to `HALT`.

All opcode, type, memory-space, and special-register encodings are taken from the C1 spec in this directory.

## Optimization Passes

The current `-O2` pipeline includes:

- Region-local constant and copy propagation.
- Integer constant folding and simple algebraic identities.
- Conservative straight-line DCE when no labels or branches are present.
- Local CSE within straight-line regions.
- Address-expression normalization for repeated global-load reuse.
- Loop address recurrence for scalar GEMM-like K loops: repeated per-iteration address `mad + mul.wide + add.u64` sequences are converted to pointer initialization plus pointer increments.

This is still a compact implementation rather than a full optimizing compiler. It does not yet implement a complete CFG data-flow framework, spill code, or a target-aware list scheduler.

## Performance Model

The organizer clarified that the performance metric is closer to warp-level dynamic executed instruction count than to a latency-weighted cycle model. `tools/aec_perf_model` therefore uses unit cost per executed AEC instruction and recognizes backward branches as loops using a default 128-iteration estimate.

Reported metrics include:

- static instruction count,
- estimated dynamic/warp-level instruction count for loops,
- dependency depth,
- load/store/branch counts,
- memory-instruction ratio,
- opcode histogram in the standalone tool.

The model is for optimization triage only. Correctness should be checked with the AEC Golden Model when available.

## Public Smoke Test

Run from this directory:

```bash
rm -rf build/c1_public
mkdir -p build/c1_public
for d in testcases/T*; do
  name=$(basename "$d")
  mkdir -p "build/c1_public/$name"
  compiler/aec-cc "$d/kernel.ptx" -O2 \
    -o "build/c1_public/$name/output.aecbin" \
    --report "build/c1_public/$name/report.json"
  disassembler/aec-objdump "build/c1_public/$name/output.aecbin" \
    > "build/c1_public/$name/output.aecasm"
  tools/aec_perf_model "build/c1_public/$name/output.aecbin" \
    > "build/c1_public/$name/perf.json"
done
```
