"""
Compiles the native C99 bit-packed BNN / INT8 / FP32 Actor kernels, verifies
bit-exact numerical equivalence between the C uint64_t XNOR-Popcount kernel and
PyTorch's BNNActorCritic, executes single-threaded wall-clock latency trials at
N=50 users, and saves results to outputs/figures/hardware_latency_bench.json.
"""
import ctypes
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import BNNActorCritic

BENCH_DIR = Path(__file__).resolve().parent
C_SRC = BENCH_DIR / "bench_edge_latency.c"
BIN_OUT = BENCH_DIR / "bench_edge_latency"
SO_OUT = BENCH_DIR / "libbnn_verify.so"


def pack_rows_uint64(weight_tensor):
    """Packs a 2D weight tensor (out_features, in_features <= 128) to uint64 words (+1 if >= 0 else 0)."""
    w_np = weight_tensor.detach().cpu().numpy()
    out_f, in_f = w_np.shape
    n_words = (in_f + 63) // 64
    packed = np.zeros((out_f, n_words), dtype=np.uint64)
    for o in range(out_f):
        for i in range(in_f):
            if w_np[o, i] >= 0.0:
                packed[o, i // 64] |= (np.uint64(1) << np.uint64(i % 64))
    return np.ascontiguousarray(packed)


def verify_pytorch_vs_c():
    torch.manual_seed(123)
    n_users = 50
    model = BNNActorCritic(n_users * 32, 6, n_users)
    model.eval()
    x = torch.randn(1, n_users * 32)
    with torch.no_grad():
        py_logits, _ = model.forward_logits(x)
    py_logits = py_logits[0].numpy().astype(np.float32)

    w1 = np.ascontiguousarray(model.actor_l1.weight.detach().numpy(), dtype=np.float32)
    b1 = np.ascontiguousarray(model.actor_l1.bias.detach().numpy(), dtype=np.float32)
    w2_bits = pack_rows_uint64(model.actor_l2.weight)
    b2 = np.ascontiguousarray(model.actor_l2.bias.detach().numpy(), dtype=np.float32)
    w3_bits = pack_rows_uint64(model.actor_l3.weight)
    b3 = np.ascontiguousarray(model.actor_l3.bias.detach().numpy(), dtype=np.float32)
    w4 = np.ascontiguousarray(model.actor_l4.weight.detach().numpy(), dtype=np.float32)
    b4 = np.ascontiguousarray(model.actor_l4.bias.detach().numpy(), dtype=np.float32)
    x_np = np.ascontiguousarray(x.view(n_users, 32).numpy(), dtype=np.float32)
    c_logits = np.zeros((n_users, 6), dtype=np.float32)

    lib = ctypes.CDLL(str(SO_OUT))
    lib.bnn_actor_forward_verify.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.bnn_actor_forward_verify(
        n_users,
        x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w2_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        b2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w3_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        b3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    max_diff = float(np.max(np.abs(py_logits - c_logits)))
    assert max_diff < 1e-5, f"PyTorch vs C mismatch: max_diff={max_diff}"
    return max_diff


def get_cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if "Model name:" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def main():
    cflags = ["-O3", "-march=native", "-std=c99", "-Wall", "-Wextra"]
    subprocess.check_call(["gcc", *cflags, str(C_SRC), "-lm", "-o", str(BIN_OUT)])
    subprocess.check_call(["gcc", *cflags, "-shared", "-fPIC", str(C_SRC), "-lm", "-o", str(SO_OUT)])

    max_diff = verify_pytorch_vs_c()
    print(f"[Equivalence Check] PASS: PyTorch BNNActorCritic vs. C uint64 XNOR-Popcount max_abs_diff = {max_diff:.2e}")

    raw = subprocess.check_output([str(BIN_OUT)], text=True)
    data = json.loads(raw)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    models = data["models"]
    t_cent = models["Centralized FP32"]["latency_us_mean"]
    t_fp32 = models["FP32-Matched"]["latency_us_mean"]
    t_int8 = models["INT8-Matched"]["latency_us_mean"]
    t_bnn = models["Proposed BNN"]["latency_us_mean"]

    data["cpu_model"] = get_cpu_model()
    data["arch"] = platform.machine()
    data["compiler"] = gcc_ver
    data["cflags"] = " ".join(cflags)
    data["pytorch_vs_c_max_abs_diff"] = max_diff
    data["speedups"] = {
        "bnn_vs_centralized_fp32": t_cent / t_bnn,
        "bnn_vs_fp32_matched": t_fp32 / t_bnn,
        "bnn_vs_int8_matched": t_int8 / t_bnn,
        "int8_vs_fp32_matched": t_fp32 / t_int8,
        "fp32_matched_vs_centralized": t_cent / t_fp32,
    }

    out_path = REPO_ROOT / "outputs" / "figures" / "hardware_latency_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"\nCPU: {data['cpu_model']} ({data['arch']}) | {gcc_ver} ({data['cflags']})")
    print(f"{'Model':17s} | {'Struct Size (KB)':>16s} | {'Latency (us/step)':>20s} | {'vs Cent.':>9s} | {'vs FP32-M':>9s}")
    print("-" * 82)
    for name in ("Centralized FP32", "FP32-Matched", "INT8-Matched", "Proposed BNN"):
        m = models[name]
        print(
            f"{name:17s} | {m['kb']:16.3f} | "
            f"{m['latency_us_mean']:8.3f} ± {m['latency_us_std']:6.3f} us | "
            f"{t_cent / m['latency_us_mean']:8.2f}x | {t_fp32 / m['latency_us_mean']:8.2f}x"
        )
    print(f"\nSaved hardware benchmark to {out_path}")


if __name__ == "__main__":
    main()
