
# benchmark

## Generated sparse executors versus cuSPARSE on Trillium GPU

One Slurm job runs SpTRSV CSR/CSC, Gauss–Seidel simple/full, and ILU0 CSR/CSC
for every supplied matrix. The decorator selects the generated schedule during
setup. Each run uses FP64 and defaults to 100 timed repetitions, five warmups,
and a leading 128-by-128 submatrix. The demo loader normalizes the matrix
values and replaces the diagonal. The Gauss–Seidel comparison uses two forward
sweeps on the sampled matrix, including its upper triangle.

The comparison times each prepared generated executor, cuSPARSE execution
alone, and cuSPARSE analysis plus execution. The times include host launch
overhead and final GPU synchronization. Setup, allocations, input restoration
between runs, host/device transfers, and compilation are outside the timer. Output
initialization and dependency resets issued by the generated launcher are
included. The cuSPARSE baselines use one-RHS SpSM for SpTRSV, SpMV plus SpSM
for Gauss–Seidel, and CSR `dcsrilu02` for both ILU0 comparisons. The scheduler,
inspector, and code generator run before timing. Outputs are checked against
CPU references before their timings are written.

From the repository root on the
[Trillium GPU login node](https://docs.scinet.utoronto.ca/index.php/Trillium_Quickstart),
set `BENCH_VENV` to your existing CUDA 12 environment and run the preflight.
It uses the same modules and interpreter as the batch job and checks package
consistency, imports, and the cuSPARSE Python bindings without opening a GPU
context.

```bash
export BENCH_VENV="$SCRATCH/venvs/gpu-backend"
bash benchmark/run_compiler_sparse_trillium.sh --check-env
```

If the environment is new, install the [repository requirements](../requirements.txt)
and `z3-solver`. This comparison uses CuPy's cuSPARSE bindings, NumPy, SciPy,
Numba CUDA, SymPy, and Z3. It runs without the C++ baseline extensions from
the `sota-compare` suite.

Submit a short GPU run first to verify CUDA initialization, compilation,
and all six numerical cases. `--test` uses a built-in synthetic matrix, one
warmup, and three timed runs per case. It does not need any matrix files.

```bash
sbatch --time=00:30:00 benchmark/run_compiler_sparse_trillium.sh --test
```

To run the default 100-run comparison on your existing matrix list, pass
the list and the directory its paths are relative to:

```bash
sbatch benchmark/run_compiler_sparse_trillium.sh \
    --matrix-list /path/to/matrix-list.txt \
    --matrix-root /path/to/suitesparse
```

Put one relative path per line. For example, `group/matrix.mtx` selects
`/path/to/suitesparse/group/matrix.mtx` with the command above. Blank lines
and lines starting with `#` are ignored. Matrices run in list order.
Without a list or positional matrix paths, the benchmark searches
`--matrix-root` recursively for square `.mtx` files. The root defaults to
`data/ss` in the repository. Use `--max-n 0` for full matrices and adjust
the Slurm time limit to suit their size.

The job records `results.csv`, `metadata.json`, and `benchmark.log` under
`$SCRATCH/compiler-sparse-results/<job-id>/`. Set `BENCH_OUTPUT_ROOT` to use a
different shared directory. The CSV includes the mean and median elapsed
time and the generated schedule for each measured case. The Slurm log
`compiler-sparse-<job-id>.out` is written in the submission directory.
After the job completes, copy its result directory to your workstation.
Replace the username, scratch path, and job ID with the values from your run.

```bash
scp -r your_user@trillium-gpu.scinet.utoronto.ca:/absolute/scratch/path/compiler-sparse-results/123456 .
```

## Table of operations

-------------------
| Operation  | Format         | Description |
|------------|----------------|-------------|
| sptrsv-fwd | CSR            | Forward substitution |
| sptrsv-bwd | CSR            | Backward substitution |
| ilu0       | CSR            | Incomplete LU factorization |
| ilu0-solve | CSR            | Solve using ILU0 factorization |
| ilu0       | CSC            | Incomplete LU factorization |
| Gauss-seidel | CSR            | Gauss-Seidel iteration |
| Cholesky   | CSC            | Cholesky factorization |
| Cholesky   | Supernodal CSC | Cholesky factorization |
| sptrsv-fwd | Supernodal CSC | Solve using Cholesky factorization |






Each operation is added as a separate benchmark. Each operation has a 
separate benchmark and implemetation file. The benchmark file is named 
`<operation>_benchmark.py` and the implementation file is named 
`<operation>.py`. 


The benchmark file loads a list of sparse matrices from the file using:
```python
mtx_list = get_matrix_list("/home/kazem/UFDB/spd_list.txt", "/home/kazem/UFDB/")
```
The list of matrices is stored in the file `spd_list.txt` and the matrices are stored in the directory `UFDB`. 

Or a few matrix paths can be hard coded as below
```python
mtx_list = [
    "/home/kazem/UFDB/Trefethen_20000b/Trefethen_20000b.mtx",
    "/home/kazem/Downloads/msc23052/msc23052.mtx",
    "/home/kazem/Downloads/olafu/olafu.mtx",
    "/home/kazem/Downloads/gyro_k/gyro_k.mtx",
    "/home/kazem/Downloads/cant/cant.mtx"
            ]
```

