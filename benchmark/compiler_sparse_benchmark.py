"""Compare the scheduler-selected sparse executors with cuSPARSE."""

import argparse
from contextlib import redirect_stdout
import csv
from functools import partial
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import time

import cupy as cp
from cupy.cuda import device as cp_device, runtime as cp_runtime
from cupy_backends.cuda.libs import cusparse as cs
from cupyx import cusparse as descriptors
from cupyx.scipy import sparse as cp_sparse
from numba import config, cuda
import numpy as np
from scipy.io import mminfo
from scipy.sparse import csc_matrix, csr_matrix, tril, triu

from compiler.decorator import parallel
from compiler.demo.matrix import DEFAULT_MAX_N, REPOSITORY_ROOT, load_matrix_market


REQUIRED_BINDINGS = (
    "spSM_createDescr", "spSM_destroyDescr", "spSM_bufferSize",
    "spSM_analysis", "spSM_solve", "spMV_bufferSize", "spMV",
    "createCsrilu02Info", "destroyCsrilu02Info", "dcsrilu02_bufferSize",
    "dcsrilu02_analysis", "dcsrilu02",
)
CSV_COLUMNS = (
    "matrix", "matrix_path", "rows", "nnz", "operation", "sweeps",
    "provider", "timing_scope", "runs", "mean_ms", "median_ms",
    "stddev_ms", "min_ms", "max_ms", "execution_mode", "threads_per_block",
    "thread_unroll", "n_warp", "dependence_protocol", "lowered_protocol",
)


def check_environment():
    """Check imports and Python bindings without creating a GPU context."""
    missing = [name for name in REQUIRED_BINDINGS if not hasattr(cs, name)]
    if missing:
        raise RuntimeError("Missing CuPy cuSPARSE bindings: " + ", ".join(missing))
    if config.ENABLE_CUDASIM:
        raise RuntimeError("Set NUMBA_ENABLE_CUDASIM=0 for this benchmark.")
    if os.environ.get("NUMBA_CUDA_USE_NVIDIA_BINDING") == "1":
        # Recent cuda-python uses cuda.bindings. Version 12.4 uses cuda.cuda.
        try:
            from cuda.bindings import driver  # noqa: F401
        except ImportError:
            from cuda import cuda as driver  # noqa: F401
    packages = {
        name: version(name) for name in ("numpy", "scipy", "numba", "sympy", "z3-solver")
    }
    packages["cupy"] = cp.__version__
    print(f"Python {sys.version.split()[0]} at {sys.executable}", flush=True)
    print("Package versions:", json.dumps(packages, sort_keys=True), flush=True)
    print("Imports and cuSPARSE Python bindings OK.", flush=True)
    return packages


class TriangularSolve:
    """Hold the buffers and descriptors for a one-RHS cuSPARSE SpSM."""

    def __init__(self, matrix, rhs, result=None):
        op_a = cs.CUSPARSE_OPERATION_NON_TRANSPOSE
        fill = cs.CUSPARSE_FILL_MODE_LOWER
        if matrix.format == "csc":
            # Use the transpose of a CSR view of the existing CSC buffers.
            matrix = matrix.T
            op_a = cs.CUSPARSE_OPERATION_TRANSPOSE
            fill = cs.CUSPARSE_FILL_MODE_UPPER
        self.matrix = cp_sparse.csr_matrix(matrix)
        self.rhs = rhs.reshape(-1, 1)
        self.output = (cp.zeros_like(rhs) if result is None else result).reshape(-1, 1)
        self.alpha = np.array(1.0)
        self.a = descriptors.SpMatDescriptor.create(self.matrix)
        self.b = descriptors.DnMatDescriptor.create(self.rhs)
        self.x = descriptors.DnMatDescriptor.create(self.output)
        self.a.set_attribute(cs.CUSPARSE_SPMAT_FILL_MODE, fill)
        self.a.set_attribute(cs.CUSPARSE_SPMAT_DIAG_TYPE, cs.CUSPARSE_DIAG_TYPE_NON_UNIT)
        self.info = cs.spSM_createDescr()
        self.args = (
            cp_device.get_cusparse_handle(), op_a, cs.CUSPARSE_OPERATION_NON_TRANSPOSE,
            self.alpha.ctypes.data, self.a.desc, self.b.desc, self.x.desc,
            cp_runtime.CUDA_R_64F, cs.CUSPARSE_SPSM_ALG_DEFAULT, self.info,
        )
        try:
            self.workspace = cp.empty(cs.spSM_bufferSize(*self.args), dtype=cp.int8)
        except Exception:
            self.close()
            raise

    def analyze(self):
        cs.spSM_analysis(*self.args, self.workspace.data.ptr)

    def launch(self):
        cs.spSM_solve(*self.args, self.workspace.data.ptr)

    def reset(self):
        self.output.fill(0.0)

    def result(self):
        return cp.asnumpy(self.output).ravel()

    def close(self):
        cs.spSM_destroyDescr(self.info)


class GaussSeidel:
    """Apply two forward sweeps using cuSPARSE SpMV and SpSM."""

    sweeps = 2

    def __init__(self, matrix, rhs, initial):
        self.b = cp.asarray(rhs)
        self.initial = cp.asarray(initial)
        self.x = self.initial.copy()
        self.sweep_rhs = cp.zeros_like(self.x)
        self.upper = cp_sparse.csr_matrix(triu(matrix, k=1, format="csr"))
        self.a = descriptors.SpMatDescriptor.create(self.upper)
        self.input_vector = descriptors.DnVecDescriptor.create(self.x)
        self.output_vector = descriptors.DnVecDescriptor.create(self.sweep_rhs)
        self.alpha = np.array(-1.0)
        self.beta = np.array(1.0)
        self.args = (
            cp_device.get_cusparse_handle(), cs.CUSPARSE_OPERATION_NON_TRANSPOSE,
            self.alpha.ctypes.data, self.a.desc, self.input_vector.desc,
            self.beta.ctypes.data, self.output_vector.desc, cp_runtime.CUDA_R_64F,
            cs.CUSPARSE_MV_ALG_DEFAULT,
        )
        self.workspace = cp.empty(cs.spMV_bufferSize(*self.args), dtype=cp.int8)
        self.lower = TriangularSolve(tril(matrix, format="csr"), self.sweep_rhs, self.x)

    def analyze(self):
        self.lower.analyze()

    def launch(self):
        for _ in range(self.sweeps):
            cp.copyto(self.sweep_rhs, self.b)
            cs.spMV(*self.args, self.workspace.data.ptr)
            self.lower.reset()
            self.lower.launch()

    def reset(self):
        cp.copyto(self.x, self.initial)

    def result(self):
        return self.lower.result()

    def close(self):
        self.lower.close()


class ILU0:
    """Hold a CSR input and workspace for the in-place cuSPARSE factorization."""

    def __init__(self, matrix):
        self.matrix = cp_sparse.csr_matrix(matrix)
        self.original = self.matrix.data.copy()
        self.descriptor = descriptors.MatDescriptor.create()
        self.descriptor.set_mat_type(cs.CUSPARSE_MATRIX_TYPE_GENERAL)
        self.descriptor.set_mat_index_base(cs.CUSPARSE_INDEX_BASE_ZERO)
        self.info = cs.createCsrilu02Info()
        self.args = (
            cp_device.get_cusparse_handle(), self.matrix.shape[0], self.matrix.nnz,
            self.descriptor.descriptor, self.matrix.data.data.ptr,
            self.matrix.indptr.data.ptr, self.matrix.indices.data.ptr, self.info,
        )
        try:
            self.workspace = cp.empty(cs.dcsrilu02_bufferSize(*self.args), dtype=cp.int8)
        except Exception:
            self.close()
            raise

    def analyze(self):
        cs.dcsrilu02_analysis(
            *self.args, cs.CUSPARSE_SOLVE_POLICY_NO_LEVEL, self.workspace.data.ptr
        )

    def launch(self):
        cs.dcsrilu02(
            *self.args, cs.CUSPARSE_SOLVE_POLICY_NO_LEVEL, self.workspace.data.ptr
        )

    def reset(self):
        cp.copyto(self.matrix.data, self.original)

    def result(self):
        return cp.asnumpy(self.matrix.data)

    def close(self):
        cs.destroyCsrilu02Info(self.info)


def measure(launch, reset, runs, warmups):
    for _ in range(warmups):
        reset()
        cuda.synchronize()
        launch()
        cuda.synchronize()
    samples = []
    for _ in range(runs):
        reset()
        cuda.synchronize()
        start = time.perf_counter_ns()
        launch()
        cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "runs": runs,
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "stddev_ms": statistics.pstdev(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def measure_library(operation, reference, timing):
    try:
        operation.analyze()
        cuda.synchronize()
        execution = measure(operation.launch, operation.reset, *timing)
        compare_result(operation.result(), reference, "cuSPARSE executor")

        def analysis_and_execution():
            operation.analyze()
            operation.launch()

        combined = measure(analysis_and_execution, operation.reset, *timing)
        compare_result(operation.result(), reference, "cuSPARSE analysis and executor")
        return execution, combined
    finally:
        operation.close()


def measure_generated(solver, arguments, output_name, reference, timing, in_place=False):
    prepared = solver.prepare_cuda_arguments(*arguments)
    cuda.synchronize()
    if in_place:
        original = prepared.copy_to_host(output_name)

    def reset():
        if in_place:
            prepared.values[output_name].copy_to_device(original)

    def launch():
        solver.cuda_launcher(*prepared.launcher_arguments)

    result = measure(launch, reset, *timing)
    compare_result(prepared.copy_to_host(output_name), reference, "generated executor")
    schedule = solver.current_schedule
    return {
        **result,
        "execution_mode": schedule.execution_mode,
        "threads_per_block": schedule.threads_per_block,
        "thread_unroll": schedule.thread_unroll,
        "n_warp": schedule.n_warp,
        "dependence_protocol": schedule.dependence_protocol,
        "lowered_protocol": solver.cuda_lowering.dependence_protocol,
    }


def compare_result(result, reference, case):
    if not np.isfinite(result).all():
        raise AssertionError(f"Non-finite result from {case}.")
    np.testing.assert_allclose(result, reference, rtol=1e-9, atol=1e-11, err_msg=case)


def make_variants():
    from compiler.demo import gauss_seidel, spilu0, sptrsv

    specifications = {
        "sptrsv_csr": (sptrsv.simple_sptrsv_csr.original_function,
                       sptrsv.FUNCTION_PROPS_CSR, "i", "j"),
        "sptrsv_csc": (sptrsv.simple_sptrsv_csc.original_function,
                       sptrsv.FUNCTION_PROPS_CSC, "i", "j"),
        "gauss_seidel_simple": (gauss_seidel.simple_gauss_seidel_csr.original_function,
                                gauss_seidel.FUNCTION_PROPS_CSR, "i", "j"),
        "gauss_seidel_full": (gauss_seidel.full_gauss_seidel_csr.original_function,
                              gauss_seidel.FUNCTION_PROPS_CSR, "i", "j"),
        "ilu0_csr": (spilu0.ilu0_csr, spilu0.FUNCTION_PROPS, "i", "j_ptr"),
        "ilu0_csc": (spilu0.ilu0_csc, spilu0.FUNCTION_PROPS, "k", None),
    }
    return {
        name: parallel(block_map=block, thread_map=thread, function_props=properties)(function)
        for name, (function, properties, block, thread) in specifications.items()
    }


def compressed_arrays(matrix):
    return matrix.indptr.astype(np.int32), matrix.indices.astype(np.int32), matrix.data


def benchmark_matrix(matrix_name, matrix, variants, timing, write_rows):
    n = matrix.shape[0]
    solution = np.linspace(1.0, 2.0, n)
    lower = tril(matrix, format="csr")
    lower.sort_indices()
    rhs = np.asarray(lower @ solution).ravel()

    for storage, constructor in (("csr", csr_matrix), ("csc", csc_matrix)):
        name = f"sptrsv_{storage}"
        print(f"{matrix_name} {name}", flush=True)
        triangular = constructor(lower)
        arguments = (*compressed_arrays(triangular), rhs, n)
        ours = measure_generated(variants[name], arguments, "x", solution, timing)
        library = measure_library(TriangularSolve(triangular, cp.asarray(rhs)), solution, timing)
        write_rows(name, triangular.nnz, 0, ours, library)

    initial = np.linspace(-1.0, 1.0, n)
    rhs = np.asarray(matrix @ solution).ravel()
    sweeps = GaussSeidel.sweeps
    off_diagonal = matrix.copy()
    off_diagonal.setdiag(0)
    off_diagonal.eliminate_zeros()
    off_diagonal.sort_indices()
    for variant in ("simple", "full"):
        name = f"gauss_seidel_{variant}"
        print(f"{matrix_name} {name}", flush=True)
        compressed = off_diagonal if variant == "simple" else matrix
        arguments = compressed_arrays(compressed)
        if variant == "simple":
            arguments += (matrix.diagonal(),)
        arguments += (rhs, initial.copy(), n, sweeps)
        reference_args = (*arguments[:-3], initial.copy(), n, sweeps)
        reference = variants[name].original_function(*reference_args)
        ours = measure_generated(variants[name], arguments, "x", reference, timing, in_place=True)
        if variant == "simple":
            simple_result = reference.copy()
            library = measure_library(GaussSeidel(matrix, rhs, initial), reference, timing)
        else:
            compare_result(reference, simple_result, "Gauss-Seidel CPU references")
        write_rows(name, compressed.nnz, sweeps, ours, library)

    for storage, constructor in (("csr", csr_matrix), ("csc", csc_matrix)):
        name = f"ilu0_{storage}"
        print(f"{matrix_name} {name}", flush=True)
        compressed = constructor(matrix)
        compressed.sort_indices()
        indptr, indices, values = compressed_arrays(compressed)
        reference = variants[name].original_function(values.copy(), indices, indptr)
        if storage == "csr":
            csr_result = reference
            library = measure_library(ILU0(matrix), reference, timing)
        else:
            reference_csr = csc_matrix((reference, indices, indptr), shape=matrix.shape).tocsr()
            compare_result(reference_csr.data, csr_result, "ILU0 CPU references")
        args = (values, indices, indptr)
        ours = measure_generated(variants[name], args, "A_data", reference, timing, in_place=True)
        write_rows(name, compressed.nnz, 0, ours, library)


def read_matrix_list(list_path, matrix_root):
    """Resolve the listed inputs against the dataset root in file order."""
    paths = []
    with list_path.expanduser().open(encoding="utf-8-sig") as matrix_list:
        for line_number, line in enumerate(matrix_list, start=1):
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            relative_path = Path(entry)
            if relative_path.is_absolute():
                raise ValueError(f"{list_path}:{line_number}: expected a relative matrix path.")
            path = (matrix_root / relative_path).resolve()
            if not path.is_file():
                raise ValueError(f"{list_path}:{line_number}: matrix file not found: {path}")
            paths.append(path)
    if not paths:
        raise ValueError(f"No matrix paths listed in {list_path}.")
    return paths


def matrix_paths(args):
    matrix_root = args.matrix_root.expanduser()
    if args.matrix_list is not None:
        return read_matrix_list(args.matrix_list, matrix_root)
    if args.matrices:
        return list(dict.fromkeys(path.expanduser().resolve(strict=True) for path in args.matrices))
    paths = []
    for path in sorted(matrix_root.rglob("*.mtx")):
        rows, columns, *_ = mminfo(path)
        if rows == columns:
            paths.append(path.resolve())
    if not paths:
        raise ValueError(f"No square Matrix Market files under {args.matrix_root}.")
    return paths


def synthetic_matrix():
    """A small diagonally dominant system with work above and below the diagonal."""
    return csr_matrix([
        [5.0, -1.0,  0.0, -0.5,  0.0,  0.0],
        [-1.0, 5.0,  0.5,  0.0,  0.0,  0.0],
        [0.5, -1.0,  5.0, -1.0,  0.0,  0.0],
        [0.0,  0.0, -0.5,  5.0,  1.0,  0.0],
        [0.0,  0.5,  0.0, -1.0,  5.0, -1.0],
        [0.0,  0.0,  0.0,  0.0,  0.5,  5.0],
    ], dtype=np.float64)


def run(args):
    packages = check_environment()
    if args.check_env:
        return
    if args.test:
        inputs = [("synthetic", None)]
    else:
        try:
            inputs = [(path.stem, path) for path in matrix_paths(args)]
        except (OSError, ValueError) as error:
            raise SystemExit(str(error)) from error
    if not cuda.is_available():
        raise RuntimeError("An NVIDIA GPU allocation is required. Use --check-env on a login node.")
    cuda.current_context()
    device = cuda.get_current_device().name
    if isinstance(device, bytes):
        device = device.decode()
    device = device.rstrip("\0 ")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timing = (args.runs, args.warmups)
    print(f"GPU {device}. Writing benchmark data to {output_dir}", flush=True)

    with (output_dir / "results.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        metadata = {
            "gpu": device,
            "python": sys.version,
            "packages": packages,
            "cuda_runtime_version": cp_runtime.runtimeGetVersion(),
            "cusparse_version": cs.getVersion(cp_device.get_cusparse_handle()),
            "git_commit": os.environ.get("BENCH_GIT_COMMIT"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "max_n": None if args.test else args.max_n,
            "runs": args.runs,
            "warmups": args.warmups,
            "test": args.test,
            "matrix_list": (
                str(args.matrix_list.expanduser().resolve()) if args.matrix_list else None
            ),
            "matrices": [name if path is None else str(path) for name, path in inputs],
        }
        (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

        def write_rows(matrix_name, path, rows, name, nnz, sweeps, generated, library):
            for provider, scope, result in (
                ("generated", "executor", generated),
                ("cusparse", "executor", library[0]),
                ("cusparse", "analysis_executor", library[1]),
            ):
                writer.writerow({
                    "matrix": matrix_name, "matrix_path": path, "rows": rows,
                    "nnz": nnz, "operation": name, "sweeps": sweeps,
                    "provider": provider, "timing_scope": scope, **result,
                })
            output.flush()
            print(
                f"  Mean ms | generated {generated['mean_ms']:.4f} | "
                f"cuSPARSE {library[0]['mean_ms']:.4f} | "
                f"cuSPARSE with analysis {library[1]['mean_ms']:.4f}",
                flush=True,
            )

        # Dependence analysis writes a diagnostic SMT file in its working directory.
        previous_dir = Path.cwd()
        with TemporaryDirectory(prefix="compiler-bench-") as temp_dir:
            os.chdir(temp_dir)
            try:
                with redirect_stdout(io.StringIO()):
                    variants = make_variants()
                for matrix_name, path in inputs:
                    matrix = (
                        synthetic_matrix() if path is None else load_matrix_market(path, args.max_n)
                    )
                    benchmark_matrix(
                        matrix_name, matrix, variants, timing,
                        partial(write_rows, matrix_name, path, matrix.shape[0]),
                    )
            finally:
                os.chdir(previous_dir)
    print(f"Completed {len(inputs)} matrices. Results are in {output_dir / 'results.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrices", type=Path, nargs="*", help="explicit Matrix Market files")
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument("--matrix-list", type=Path, help="text file of paths relative to --matrix-root")
    input_mode.add_argument("--test", action="store_true", help="run a short GPU check on a synthetic matrix")
    parser.add_argument(
        "--matrix-root", type=Path, default=REPOSITORY_ROOT / "data" / "ss",
        help="base directory for list entries, or for recursive discovery without a list",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("compiler-benchmark-results"))
    parser.add_argument("--runs", type=int, help="timed runs per case (default: 100, or 3 with --test)")
    parser.add_argument("--warmups", type=int, help="warmups per case (default: 5, or 1 with --test)")
    parser.add_argument("--max-n", type=int, default=DEFAULT_MAX_N, help="use 0 for the full matrix")
    parser.add_argument("--check-env", action="store_true", help="check imports without using a GPU")
    args = parser.parse_args()
    if args.matrices and (args.matrix_list or args.test):
        parser.error("provide positional matrix paths, --matrix-list, or --test")
    if args.runs is None:
        args.runs = 3 if args.test else 100
    if args.warmups is None:
        args.warmups = 1 if args.test else 5
    if args.runs < 1 or args.warmups < 1 or args.max_n < 0:
        parser.error("--runs and --warmups must be positive, and --max-n must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
