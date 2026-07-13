# Limits and Missing Information

## C1

- The repository provides public PTX files but no local C1 binary verifier, AEC
  golden model, cycle model, or official `.aecbin` schema checker.
- The submitted C1 baseline therefore verifies only the documented command-line
  flow on public PTX inputs: `aec-cc input.ptx -O2 -o output.aecbin` followed by
  `aec-objdump output.aecbin`.
- Without the official verifier, I cannot prove that the generated container is
  accepted by the hidden C1 golden model.

## C2

- `Track-C/C2-runtime/starter-kit/lib/libaec_device.so` is missing from this
  checkout, although the Makefile, docs, and grader all require it.
- To run public cases locally, I added `src/aec_device_stub.cpp` and a Makefile
  rule that builds a compatible local `lib/libaec_device.so`. This is a local
  replacement for the absent file, not the official controlled device library.
- The C2 public score reported in this workspace is therefore a self-test against
  the local compatible device stub plus the provided public grader. With the
  official device library restored, the runtime should be retested.

## C3

- The base shell resolves `python3` differently depending on working directory:
  the repository root used conda Python 3.13, while `Track-C/C3-scheduler`
  resolved to Homebrew Python 3.14.
- ONNX dependencies were installed for conda Python 3.13 and C3 public self-tests
  were run with `/Users/a19342/miniconda3/bin/python3`.
- Homebrew Python 3.14 in this environment does not have `onnx`/`onnxruntime`
  installed and refused user installation because it is externally managed.
