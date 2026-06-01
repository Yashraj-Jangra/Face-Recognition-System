"""
Benchmark Runner
================
Measures TFLite model latency and reports model sizes.
Run this after export_mobilefacenet.py and export_yunet.py.

Requirements:
    pip install tensorflow numpy pillow

Usage:
    python benchmark_runner.py
"""

import time
import pathlib
import statistics
import numpy as np

MODELS_DIR = pathlib.Path(__file__).parent.parent / "models"

MODELS = {
    "YuNet (FP16)": {
        "path": MODELS_DIR / "yunet.tflite",
        "input_shape": (1, 120, 160, 3),
        "input_dtype": "float32",
        "warmup": 5,
        "runs": 50,
    },
    "MobileFaceNet (INT8)": {
        "path": MODELS_DIR / "mobilefacenet_int8.tflite",
        "input_shape": (1, 112, 112, 3),
        "input_dtype": "uint8",
        "warmup": 5,
        "runs": 50,
    },
}

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False


def benchmark_model(name: str, cfg: dict) -> dict:
    model_path = cfg["path"]
    if not model_path.exists():
        print(f"  ⚠  {name}: model file not found at {model_path}")
        return {}

    size_kb = model_path.stat().st_size / 1024
    print(f"\n{'─'*60}")
    print(f"  Model : {name}")
    print(f"  Path  : {model_path}")
    print(f"  Size  : {size_kb:.1f} KB  ({size_kb/1024:.2f} MB)")

    if not HAS_TF:
        print("  TensorFlow not installed — skipping latency test.")
        return {"size_kb": size_kb}

    interp = tf.lite.Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    inp_detail = interp.get_input_details()[0]
    dtype = np.uint8 if cfg["input_dtype"] == "uint8" else np.float32
    dummy = np.random.randint(0, 255, cfg["input_shape"]).astype(dtype)

    # Warmup
    for _ in range(cfg["warmup"]):
        interp.set_tensor(inp_detail["index"], dummy)
        interp.invoke()

    # Benchmark
    latencies = []
    for _ in range(cfg["runs"]):
        t0 = time.perf_counter()
        interp.set_tensor(inp_detail["index"], dummy)
        interp.invoke()
        latencies.append((time.perf_counter() - t0) * 1000)

    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(0.95 * len(latencies))]
    min_l = min(latencies)
    max_l = max(latencies)

    print(f"  Runs  : {cfg['runs']}  (after {cfg['warmup']} warmup)")
    print(f"  P50   : {p50:.1f} ms")
    print(f"  P95   : {p95:.1f} ms")
    print(f"  Min   : {min_l:.1f} ms")
    print(f"  Max   : {max_l:.1f} ms")

    return {
        "size_kb": size_kb,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "min_ms": round(min_l, 2),
        "max_ms": round(max_l, 2),
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  FaceAuth TFLite Model Benchmark")
    print("  Platform: CPU (no GPU delegate on desktop)")
    print("=" * 60)

    results = {}
    for name, cfg in MODELS.items():
        results[name] = benchmark_model(name, cfg)

    # Summary table
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'─'*60}")
    print(f"  {'Model':<28} {'Size':>8} {'P50':>8} {'P95':>8}")
    print(f"{'─'*60}")
    for name, r in results.items():
        if r:
            print(
                f"  {name:<28} "
                f"{r.get('size_kb', 0)/1024:>6.2f}MB "
                f"{r.get('p50_ms', 0):>6.1f}ms "
                f"{r.get('p95_ms', 0):>6.1f}ms"
            )

    # Combined pipeline estimate
    total_models_mb = sum(
        r.get("size_kb", 0) / 1024 for r in results.values() if r
    )
    total_p50_ms = sum(r.get("p50_ms", 0) for r in results.values() if r)
    print(f"{'─'*60}")
    print(f"  {'COMBINED PIPELINE':<28} {total_models_mb:>6.2f}MB {total_p50_ms:>6.1f}ms")
    print(f"{'='*60}")
    print("\n  Note: On-device latency (Snapdragon 680, ARM CPU) is typically")
    print("  30–60% of desktop Python TFLite latency.")
    print("  Target: combined pipeline < 500ms on mid-range device.")
    print()
