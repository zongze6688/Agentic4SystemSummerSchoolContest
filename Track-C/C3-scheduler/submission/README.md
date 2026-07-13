# C3 Submission

Command templates:

```bash
python3 export_dag.py --onnx {onnx} --output {output}
python3 infer.py --onnx {onnx} --input {input} --output {output} --batch-size 256
```

The implementation uses ONNX Runtime for C3.5 when available and exports a plain
DAG JSON for C3.1. The `scheduler/` package also exposes graph import,
decomposition, fusion and memory planning hooks for the C3.2-C3.4 review tests.
