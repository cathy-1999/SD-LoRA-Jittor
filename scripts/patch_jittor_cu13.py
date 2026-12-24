"""Idempotent compatibility patcher for Jittor 1.3.11.0 on CUDA 13.x + cuDNN 9 + Python 3.13 (e.g., Google Colab).

Usage:
    python3 scripts/patch_jittor_cu13.py
"""
import importlib.util
import os
import pathlib
import re
import subprocess
import zipfile


def _check_pp_balance(path: pathlib.Path, text: str) -> None:
    opens = len(re.findall(r"^\s*#\s*(?:if|ifdef|ifndef)\b", text, re.MULTILINE))
    closes = len(re.findall(r"^\s*#\s*endif\b", text, re.MULTILINE))
    if opens != closes:
        raise RuntimeError(f"Unbalanced preprocessor directives in {path}: {opens} #if* vs {closes} #endif")


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    if new in text:
        return text
    if old not in text:
        print(f"[WARN] Snippet not found for {label}", flush=True)
        return text
    return text.replace(old, new, 1)


def main() -> None:
    spec = importlib.util.find_spec("jittor")
    if spec is None or spec.origin is None:
        raise RuntimeError("jittor is not installed")
    jt_dir = pathlib.Path(spec.origin).parent

    nvcc_out = subprocess.check_output("nvcc --version", shell=True, text=True)
    is_cu13 = "release 13." in nvcc_out
    print(f"[INFO] jittor={jt_dir} | is_cu13={is_cu13}", flush=True)

    # 1. Python 3.13 PEP 667 fix: exec() inside function no longer mutates locals()
    cp = jt_dir / "compiler.py"
    cs = cp.read_text()
    old_exec = '        with jit_utils.import_scope(dlopen_flags):\n            exec(f"import {gen_name}")\n    mod = locals()[gen_name]'
    new_exec = '        ns = {}\n        with jit_utils.import_scope(dlopen_flags):\n            exec(f"import {gen_name}", ns)\n        mod = ns[gen_name]'
    if old_exec in cs:
        cs = cs.replace(old_exec, new_exec, 1)
        print("[PATCHED] compiler.py (Python 3.13 exec/locals)", flush=True)

    if is_cu13:
        old_std = "    nvcc_flags += convert_nvcc_flags(cc_flags)"
        new_std = '    nvcc_flags += convert_nvcc_flags(cc_flags).replace("-std=c++14", "-std=c++17")'
        if old_std in cs and new_std not in cs:
            cs = cs.replace(old_std, new_std, 1)
            print("[PATCHED] compiler.py (nvcc -> -std=c++17)", flush=True)
        old_arch = "    max_arch = 90\n    if nvcc_version < [11,]:"
        new_arch = "    max_arch = 120 if nvcc_version >= [12, 8] else 90\n    if nvcc_version < [11,]:"
        if old_arch in cs:
            cs = cs.replace(old_arch, new_arch, 1)
            print("[PATCHED] compiler.py (max_arch=120 for nvcc>=12.8)", flush=True)
    cp.write_text(cs)

    if not is_cu13:
        return

    # 2. helper_cuda.h: CUDA 13 removed computeMode / clockRate from cudaDeviceProp
    hc = jt_dir / "extern/cuda/inc/helper_cuda.h"
    hs = hc.read_text()
    if "CUDART_VERSION < 13000" not in hs:
        hs = _replace_once(
            hs,
            "  if (deviceProp.computeMode == cudaComputeModeProhibited) {",
            "#if CUDART_VERSION < 13000\n  if (deviceProp.computeMode == cudaComputeModeProhibited) {\n#else\n  int _cm = 0; cudaDeviceGetAttribute(&_cm, cudaDevAttrComputeMode, devID);\n  if (_cm == cudaComputeModeProhibited) {\n#endif",
            "helper_cuda.h computeMode (devID)",
        )
        hs = _replace_once(
            hs,
            "    if (deviceProp.computeMode != cudaComputeModeProhibited) {",
            "#if CUDART_VERSION < 13000\n    if (deviceProp.computeMode != cudaComputeModeProhibited) {\n#else\n    int _cm = 0; cudaDeviceGetAttribute(&_cm, cudaDevAttrComputeMode, current_device);\n    if (_cm != cudaComputeModeProhibited) {\n#endif",
            "helper_cuda.h computeMode (current_device)",
        )
        hs = _replace_once(
            hs,
            "      uint64_t compute_perf = (uint64_t)deviceProp.multiProcessorCount *\n                              sm_per_multiproc * deviceProp.clockRate;",
            "#if CUDART_VERSION < 13000\n      uint64_t compute_perf = (uint64_t)deviceProp.multiProcessorCount *\n                              sm_per_multiproc * deviceProp.clockRate;\n#else\n      int _cr = 0; cudaDeviceGetAttribute(&_cr, cudaDevAttrClockRate, current_device);\n      uint64_t compute_perf = (uint64_t)deviceProp.multiProcessorCount *\n                              sm_per_multiproc * _cr;\n#endif",
            "helper_cuda.h clockRate",
        )
        hs = _replace_once(
            hs,
            "        (deviceProp.computeMode != cudaComputeModeProhibited)) {",
            "#if CUDART_VERSION < 13000\n        (deviceProp.computeMode != cudaComputeModeProhibited)) {\n#else\n        true) {\n#endif",
            "helper_cuda.h computeMode (gpuGetMaxGflopsDeviceId)",
        )
        _check_pp_balance(hc, hs)
        hc.write_text(hs)
        print("[PATCHED] helper_cuda.h", flush=True)
    else:
        _check_pp_balance(hc, hs)

    # 3. code_softmax.py: cub::Max() removed in CCCL 3.x
    sm = jt_dir / "other/code_softmax.py"
    ss = sm.read_text()
    if "cub::Max()" in ss:
        sm.write_text(ss.replace("cub::Max()", "cuda::maximum<>()"))
        print("[PATCHED] code_softmax.py", flush=True)

    # 4. cuDNN 9 removed v6 RNN APIs
    cudnn_dir = jt_dir / "extern/cuda/cudnn"
    rh = cudnn_dir / "inc/cudnn_rnn_descriptor.h"
    rhs = rh.read_text()
    if "CUDNN_MAJOR < 9" not in rhs:
        for old_fn, marker, fallback in [
            ("cudnnSetRNNDescriptor_v6(", "CUDNN_DATA_FLOAT\n        ));", 'LOGf << "cudnnSetRNNDescriptor_v6 unavailable in cuDNN 9+";'),
            ("cudnnGetRNNParamsSize(", "CUDNN_DATA_FLOAT\n        ));", 'size = 0; LOGf << "cudnnGetRNNParamsSize unavailable in cuDNN 9+";'),
            ("cudnnGetRNNWorkspaceSize(", "xDesc, &size\n        ));", 'size = 0; LOGf << "cudnnGetRNNWorkspaceSize unavailable in cuDNN 9+";'),
            ("cudnnGetRNNTrainingReserveSize(", "xDesc, &size\n        ));", 'size = 0; LOGf << "cudnnGetRNNTrainingReserveSize unavailable in cuDNN 9+";'),
        ]:
            if old_fn in rhs:
                i = rhs.index(f"        checkCudaErrors({old_fn}")
                j = rhs.index(marker, i) + len(marker)
                rhs = rhs[:i] + f"#if CUDNN_MAJOR < 9\n{rhs[i:j]}\n#else\n        {fallback}\n#endif" + rhs[j:]
        _check_pp_balance(rh, rhs)
        rh.write_text(rhs)
        print("[PATCHED] cudnn_rnn_descriptor.h", flush=True)

    rcc = cudnn_dir / "src/cudnn_rnn_descriptor.cc"
    rccs = rcc.read_text()
    if "CUDNN_MAJOR < 9" not in rccs:
        i = rccs.index("            checkCudaErrors(cudnnGetRNNLinLayerMatrixParams(")
        j = rccs.index("    checkCudaErrors(cudnnDestroyTensorDescriptor(xDesc));", i)
        rccs_new = rccs[:i] + '#if CUDNN_MAJOR < 9\n' + rccs[i:j] + '#else\n            LOGf << "cudnnGetRNNLinLayer unavailable in cuDNN 9+";\n#endif\n        }\n    }\n\n' + rccs[j:]
        _check_pp_balance(rcc, rccs_new)
        rcc.write_text(rccs_new)
        print("[PATCHED] cudnn_rnn_descriptor.cc", flush=True)

    rop = cudnn_dir / "ops/cudnn_rnn_op.cc"
    rops = rop.read_text()
    if "CUDNN_MAJOR < 9" not in rops:
        i = rops.index("    if (is_train) {\n        checkCudaErrors(cudnnRNNForwardTraining(")
        j = rops.index("    for (int i = 0; i < seq_length; i++) {", i)
        rops_new = rops[:i] + '#if CUDNN_MAJOR < 9\n' + rops[i:j] + '#else\n    LOGf << "cuDNN v6 RNN fwd unavailable in cuDNN 9+";\n#endif\n\n' + rops[j:]
        _check_pp_balance(rop, rops_new)
        rop.write_text(rops_new)
        print("[PATCHED] cudnn_rnn_op.cc", flush=True)

    rbop = cudnn_dir / "ops/cudnn_rnn_backward_x_op.cc"
    rbops = rbop.read_text()
    if "CUDNN_MAJOR < 9" not in rbops:
        i = rbops.index("    checkCudaErrors(cudnnRNNBackwardData(")
        j = rbops.index("    for (int i = 0; i < seq_length; ++i) {", i)
        rbops_new = rbops[:i] + '#if CUDNN_MAJOR < 9\n' + rbops[i:j] + '#else\n    LOGf << "cuDNN v6 RNN bwd unavailable in cuDNN 9+";\n#endif\n\n' + rbops[j:]
        _check_pp_balance(rbop, rbops_new)
        rbop.write_text(rbops_new)
        print("[PATCHED] cudnn_rnn_backward_x_op.cc", flush=True)

    # 5. cuDNN 9 .so aliases & header symlink if missing from /usr/local/cuda/include
    for d in [pathlib.Path("/usr/lib/x86_64-linux-gnu"), pathlib.Path("/usr/local/cuda/lib64")]:
        if (d / "libcudnn_ops.so").exists():
            for dst, src in {
                "libcudnn_ops_infer.so": "libcudnn_ops.so",
                "libcudnn_ops_train.so": "libcudnn_ops.so",
                "libcudnn_cnn_infer.so": "libcudnn_cnn.so",
                "libcudnn_cnn_train.so": "libcudnn_cnn.so",
            }.items():
                p = d / dst
                if not p.exists():
                    os.symlink(src, p)
                    print(f"[LINKED] {p} -> {src}", flush=True)

    dst_hdr = pathlib.Path("/usr/local/cuda/include/cudnn.h")
    if not dst_hdr.exists():
        found = subprocess.check_output("find /usr -name 'cudnn.h' 2>/dev/null | head -n 1", shell=True, text=True).strip()
        if found:
            src_dir = pathlib.Path(found).parent
            for f in src_dir.glob("cudnn*.h"):
                dst = pathlib.Path("/usr/local/cuda/include") / f.name
                if not dst.exists():
                    os.symlink(f, dst)
            print(f"[LINKED] cudnn*.h from {src_dir}", flush=True)

    # 6. Pre-download & patch cutt-1.2
    cutt_root = pathlib.Path.home() / ".cache/jittor/cutt"
    cutt_root.mkdir(parents=True, exist_ok=True)
    if not (cutt_root / "cutt-1.2").exists():
        subprocess.check_call(f"curl -fL --retry 3 -o {cutt_root}/cutt-1.2.zip https://codeload.github.com/Jittor/cutt/zip/v1.2", shell=True)
        with zipfile.ZipFile(cutt_root / "cutt-1.2.zip") as zf:
            zf.extractall(cutt_root)
    for fn, repls in [
        ("src/cuttGpuModel.cpp", [
            ("double mem_BW = (double)(prop.memoryClockRate*2*(prop.memoryBusWidth/8))/1.0e6;",
             "#if CUDART_VERSION < 13000\n  double mem_BW = (double)(prop.memoryClockRate*2*(prop.memoryBusWidth/8))/1.0e6;\n#else\n  int _mcr=0,_dv=0; cudaGetDevice(&_dv); cudaDeviceGetAttribute(&_mcr,cudaDevAttrMemoryClockRate,_dv);\n  double mem_BW = (double)(_mcr*2*(prop.memoryBusWidth/8))/1.0e6;\n#endif"),
            ("double freq = (double)prop.clockRate/1.0e6;",
             "#if CUDART_VERSION < 13000\n  double freq = (double)prop.clockRate/1.0e6;\n#else\n  int _cr=0,_dv2=0; cudaGetDevice(&_dv2); cudaDeviceGetAttribute(&_cr,cudaDevAttrClockRate,_dv2);\n  double freq = (double)_cr/1.0e6;\n#endif"),
        ]),
        ("src/cuttplan.cpp", [
            ("double freq_SM = (double)(prop.clockRate*1000)*(double)prop.multiProcessorCount;",
             "#if CUDART_VERSION < 13000\n  double freq_SM = (double)(prop.clockRate*1000)*(double)prop.multiProcessorCount;\n#else\n  int _cr=0,_dv=0; cudaGetDevice(&_dv); cudaDeviceGetAttribute(&_cr,cudaDevAttrClockRate,_dv);\n  double freq_SM = (double)(_cr*1000)*(double)prop.multiProcessorCount;\n#endif"),
        ]),
    ]:
        fp = cutt_root / "cutt-1.2" / fn
        fs = fp.read_text()
        if "CUDART_VERSION" not in fs:
            for o, n in repls:
                fs = fs.replace(o, n, 1)
            fp.write_text(fs)
            print(f"[PATCHED] {fp}", flush=True)

    print("[DONE] Patch check complete. Export CUTT_PATH=$HOME/.cache/jittor/cutt/cutt-1.2 before importing jittor.", flush=True)


if __name__ == "__main__":
    main()
