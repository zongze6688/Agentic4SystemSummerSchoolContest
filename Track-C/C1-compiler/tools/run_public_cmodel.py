#!/usr/bin/env python3
import argparse
import json
import math
import platform
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path


DTYPE_SIZE = {"f32": 4}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def pack_f32(values):
    return struct.pack("<" + "f" * len(values), *values)


def unpack_f32(data):
    if len(data) % 4:
        raise ValueError("f32 buffer size is not multiple of 4")
    return list(struct.unpack("<" + "f" * (len(data) // 4), data))


def rand_f32(numel, seed):
    rng = random.Random(seed)
    return [f32(rng.uniform(-1.0, 1.0)) for _ in range(numel)]


def zero_f32(numel):
    return [0.0] * numel


def align(x, a):
    return (x + a - 1) // a * a


def u32(value):
    return struct.pack("<I", int(value) & 0xFFFFFFFF)


def u64(value):
    return struct.pack("<Q", int(value) & 0xFFFFFFFFFFFFFFFF)


def buffer_numel(spec):
    if "numel" in spec:
        return int(spec["numel"])
    n = 1
    for d in spec["shape"]:
        n *= int(d)
    return n


def make_buffer(spec):
    numel = buffer_numel(spec)
    init = spec.get("init", "zero")
    if init == "zero":
        return zero_f32(numel)
    if init == "rand_uniform":
        return rand_f32(numel, int(spec.get("seed", 0)))
    raise ValueError(f"unsupported init {init}")


def allocate_buffers(manifest):
    addr = 256
    out = {}
    for name, spec in manifest["buffers"].items():
        addr = align(addr, 256)
        size = buffer_numel(spec) * DTYPE_SIZE[spec["dtype"]]
        out[name] = (addr, size)
        addr += size
    return out, addr


def pack_pmem(manifest, addrs):
    off = 0
    entries = []
    for p in manifest["params"]:
        typ = p["type"]
        size = 8 if typ in {"u64", "b64"} else 4
        off = align(off, size)
        if p["kind"] == "gmem_ptr":
            value = addrs[p["buffer"]][0]
        else:
            value = p["value"]
        data = u64(value) if size == 8 else u32(value)
        entries.append((off, data))
        off += size
    total = align(off, 8)
    pmem = bytearray(total)
    for off, data in entries:
        pmem[off:off + len(data)] = data
    return bytes(pmem)


def reference(case_name, buffers):
    if case_name == "T1_basic_lowering":
        return "c", [f32(f32(a + b)) for a, b in zip(buffers["a"], buffers["b"])]
    if case_name == "T2_scalar_optimization":
        out = []
        for x, y in zip(buffers["x"], buffers["y"]):
            s = f32(x + y)
            out.append(f32(f32(s * s) + x))
        return "out", out
    if case_name == "T3_memory_reuse":
        out = []
        for x, y, z in zip(buffers["x"], buffers["y"], buffers["z"]):
            out.append(f32(f32(x * y) + f32(x * z)))
        return "out", out
    if case_name == "T4_register_scheduling":
        out = []
        for a, b, c, d in zip(buffers["a"], buffers["b"], buffers["c"], buffers["d"]):
            t1 = f32(a + b)
            t2 = f32(c - d)
            t3 = f32(t1 * t2)
            t4 = f32(a * c)
            t5 = f32(b + d)
            t6 = f32(t4 * t5)
            out.append(f32(t3 + t6))
        return "out", out
    if case_name == "T5_scalar_gemm":
        a = buffers["A"]
        b = buffers["B"]
        m = n = kdim = 128
        out = [0.0] * (m * n)
        for i in range(m):
            row = i * n
            arow = i * kdim
            for j in range(n):
                acc = 0.0
                for k in range(kdim):
                    acc = f32(acc + f32(a[arow + k] * b[k * n + j]))
                out[row + j] = acc
        return "C", out
    raise ValueError(f"unknown case {case_name}")


def compare(got, exp, atol, rtol):
    max_abs = 0.0
    max_rel = 0.0
    bad = 0
    first_bad = None
    for i, (g, e) in enumerate(zip(got, exp)):
        abs_err = abs(g - e)
        rel_err = abs_err / max(abs(e), 1e-30)
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        if not (abs_err <= atol + rtol * abs(e)):
            bad += 1
            if first_bad is None:
                first_bad = (i, g, e, abs_err, rel_err)
    return bad == 0, {"bad": bad, "max_abs": max_abs, "max_rel": max_rel, "first_bad": first_bad}


def choose_cmodel(root, explicit):
    if explicit:
        return Path(explicit)
    sysname = platform.system().lower()
    machine = platform.machine().lower()
    release_dir = root / "aec-cmodel"
    if not release_dir.exists():
        release_dir = root / "aec-cmodel-release"
    if sysname == "darwin" and machine in {"arm64", "aarch64"}:
        return release_dir / "bin/aec-precise-macos-arm64"
    return release_dir / "bin/aec-precise-linux-x86_64"


def run_case(root, case_dir, out_root, cmodel, keep):
    case_name = case_dir.name
    manifest = json.loads((case_dir / "manifest.json").read_text())
    work = out_root / case_name
    work.mkdir(parents=True, exist_ok=True)

    addrs, gmem_end = allocate_buffers(manifest)
    buffers = {name: make_buffer(spec) for name, spec in manifest["buffers"].items()}
    for name, values in buffers.items():
        (work / f"input_{name}.bin").write_bytes(pack_f32(values))
    (work / "pmem.bin").write_bytes(pack_pmem(manifest, addrs))

    program = work / "output.aecbin"
    report = work / "compile_report.json"
    subprocess.run([str(root / "compiler/aec-cc"), str(case_dir / "kernel.ptx"), "-O2",
                    "-o", str(program), "--report", str(report)], check=True)

    output_name, expected = reference(case_name, buffers)
    out_addr, out_size = addrs[output_name]
    dump = work / f"dump_{output_name}.bin"
    cmd = [
        str(cmodel),
        "--program", str(program),
        "--grid", ",".join(str(x) for x in manifest["gridDim"]),
        "--block", ",".join(str(x) for x in manifest["blockDim"]),
        "--gmem-size", str(align(gmem_end, 256)),
        "--cmem-size", "65536",
        "--pmem-size", "65536",
        "--smem-size", "65536",
        "--lmem-size", "4096",
        "--max-steps", "50000000",
        "--load", f"pmem:0:{work / 'pmem.bin'}",
    ]
    for name, (_addr, _size) in addrs.items():
        cmd += ["--load", f"gmem:{_addr}:{work / ('input_' + name + '.bin')}"]
    cmd += ["--dump", f"{out_addr}:{out_size}:{dump}"]
    proc = subprocess.run(cmd, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout = proc.stdout.strip().splitlines()
    status = json.loads(stdout[-1]) if stdout else {"status": "missing", "error": "no stdout"}
    if proc.returncode != 0 or status.get("status") != "done":
        raise RuntimeError(f"{case_name} cmodel failed rc={proc.returncode} status={status} stderr={proc.stderr}")

    got = unpack_f32(dump.read_bytes())
    atol = float(manifest["check"].get("atol", 1e-6))
    rtol = float(manifest["check"].get("rtol", 1e-6))
    ok, detail = compare(got, expected, atol, rtol)
    if not keep:
        pass
    return {
        "case": case_name,
        "ok": ok,
        "steps": status.get("steps"),
        "instructions": program.stat().st_size // 16,
        "output": output_name,
        **detail,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmodel", default=None)
    ap.add_argument("--out", default=str(root / "build/public_cmodel"))
    ap.add_argument("--case", action="append", default=None)
    ap.add_argument("--keep", action="store_true")
    ns = ap.parse_args()
    cmodel = choose_cmodel(root, ns.cmodel)
    if not cmodel.exists():
        raise SystemExit(f"missing cmodel: {cmodel}")
    out_root = Path(ns.out)
    out_root.mkdir(parents=True, exist_ok=True)
    runnable_cmodel = out_root / cmodel.name
    if not runnable_cmodel.exists() or runnable_cmodel.stat().st_size != cmodel.stat().st_size:
        shutil.copy2(cmodel, runnable_cmodel)
    runnable_cmodel.chmod(runnable_cmodel.stat().st_mode | 0o111)
    cases = sorted((root / "testcases").glob("T*"))
    if ns.case:
        wanted = set(ns.case)
        cases = [c for c in cases if c.name in wanted]
    results = []
    failed = False
    for case_dir in cases:
        try:
            result = run_case(root, case_dir, out_root, runnable_cmodel, ns.keep)
        except Exception as e:
            result = {"case": case_dir.name, "ok": False, "error": str(e)}
        results.append(result)
        if result.get("ok"):
            print(f"{result['case']}: PASS steps={result['steps']} inst={result['instructions']} max_abs={result['max_abs']:.3g}")
        else:
            failed = True
            print(f"{result['case']}: FAIL {result}", file=sys.stderr)
    (out_root / "summary.json").write_text(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
