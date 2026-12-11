# Environment and dependency verification

This document records **what was actually executed and observed**, and separates it from what is only
reported. It accompanies `requirements.txt` (human-maintained top-level pins) and `requirements.lock`
(fully resolved, hash-pinned Python 3.12 environment).

Verification date: **2026-12-10** — Linux sandbox (§4.1–§4.2) and the project owner's Windows machine
(§4.5, added after the Phase 5 follow-up verification).

Phase 5 scope note: this document was revised after Phase 5 was merged, to replace the *pending* Windows
and CUDA status with the verification results supplied by the project owner. No lockfile, requirement,
code, test, script, artifact, dataset or schema was changed by that revision — only this file.

---

## 1. Two environments, and they are not the same thing

| | Sandbox verification environment | Project owner's Windows machine |
|---|---|---|
| Status | **Executed and measured in this session** | **Verified on the actual machine** (§4.5); separate from the sandbox |
| OS | Linux x86_64 (glibc 2.36), 2 vCPU, ~3 GB RAM | Windows, 64-bit |
| Python | CPython **3.12.9** (built from source in the sandbox; the image ships only 3.11 and no dev headers) | CPython **3.12.10**, isolated virtual environment at `D:\AIProjects\.venvs\netguard-phase5` |
| Dependency installer | uv 0.13.14 | uv 0.13.14 (`uv pip sync`), plus `python -m pip` for checks |
| PyTorch | 2.9.1, `torch.version.cuda == "12.8"`, `cuda.is_available() is False` | 2.9.1+cu128 **from the cu128 index**, `cuda.is_available() is True` |
| GPU | **None.** No `nvidia-smi` binary | NVIDIA GeForce RTX 5080 detected; GPU matrix multiplication on `cuda:0` succeeded |
| XGBoost | 3.4.1 (no CUDA device present, so GPU training/eval was never exercised here) | 3.4.1 (CUDA build usability was recorded earlier in Phases 2–3; not re-asserted by this verification) |
| Commit under test | `fcbc52df91b5dfa8c103e55b3645f84b9243140a` (sandbox work ran on the tree-identical pre-squash commit `743aba8`) | `fcbc52df91b5dfa8c103e55b3645f84b9243140a` |

**Two claims must not be blended.** The sandbox has no GPU, so the Linux verification in §4.1–§4.3 is
**not** evidence of CUDA behaviour and says nothing about GPU execution. CUDA behaviour is evidenced
**only** by the owner's Windows run in §4.5 (cu128 wheel installed as an explicit override, CUDA available,
GPU matmul completed).

**The universal lockfile does not install the CUDA wheel.** `uv pip sync requirements.lock` installs the
standard PyPI PyTorch build; on the owner's machine the GPU-enabled wheel was obtained afterwards with an
explicit `--index-url https://download.pytorch.org/whl/cu128` override (§4.4, §4.5). That override is a
separate, deliberate step and is not implied by the lock.

## 2. Why Python 3.12 is a hard requirement

`requirements.txt` pins `xgboost==3.4.1`, whose PyPI metadata declares `Requires-Python: >=3.12`.
Installing the project on Python 3.11 therefore cannot satisfy the pin. This is a metadata fact from the
package index, not an inference from the code.

## 3. Lockfile: what it is

`requirements.lock` was generated from the unchanged `requirements.txt`:

```bash
uv 0.13.14 pip compile requirements.txt --universal --python-version 3.12 \
    --generate-hashes --no-annotate --no-header -o requirements.lock
```

| Property | Value |
|---|---|
| Resolver | uv 0.13.14, index: PyPI, resolution date 2026-12-10 |
| Packages | 106 (14 direct pins + transitive closure) |
| Hashes | 1,701 `sha256` hashes |
| Scope | **Universal**: one file for Linux/macOS/Windows, using environment markers |
| Linux-only members | 17 packages — `triton` and 16 `nvidia-*` CUDA wheels (`nvidia-cublas-cu12`, `nvidia-cuda-cupti-cu12`, `nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, `nvidia-cufile-cu12`, `nvidia-curand-cu12`, `nvidia-cusolver-cu12`, `nvidia-cusparse-cu12`, `nvidia-cusparselt-cu12`, `nvidia-nccl-cu12`, `nvidia-nccl-cu13`, `nvidia-nvjitlink-cu12`, `nvidia-nvshmem-cu12`, `nvidia-nvtx-cu12`) — all carry `sys_platform == 'linux'` markers and are skipped on Windows |
| Windows-applicable members | 89 packages (106 − 17) |

`requirements.txt` was **not modified**. The lock is an additional, optional artifact for exact
environments.

## 4. Verification performed

### 4.1 uv install path — documented method (Linux sandbox, CPython 3.12.9)

```bash
uv venv --python 3.12 .venv312
uv pip sync --python .venv312/bin/python requirements.lock   # Windows: .venv312\Scripts\python.exe
```

| Check | Result |
|---|---|
| `uv pip sync` | installed all 106 locked packages, no hash or marker errors |
| `python -m pytest -q` | **34 passed**, 14 warnings, 4.16 s |
| `uv pip check` | `All installed packages are compatible` (105 checked) |
| Import of every direct pin | `torch 2.9.1+cu128`, `xgboost 3.4.1`, `lightgbm 4.5.0`, `pandas 2.2.3`, `numpy 2.1.3`, `scikit-learn 1.5.2`, `scipy 1.18.1`, `streamlit 1.41.1`, `supabase 2.10.0`, `pyarrow 18.1.0`, `matplotlib 3.9.3`, `seaborn 0.13.2`, `joblib 1.4.2`, `huggingface-hub 0.27.1`, `pytest 8.3.4` — all imported successfully |

### 4.2 pip install path — also works, not the primary recommendation (Linux sandbox)

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
```

| Check | Result |
|---|---|
| `pip 26.3.1` install with `--require-hashes` | **succeeded**; every downloaded wheel matched its recorded hash |
| `python -m pip check` | `No broken requirements found.` |
| `python -m pytest -q` in that pip-installed environment | **34 passed**, 3.04 s |
| `pip install --dry-run --require-hashes -r requirements.lock` (plain, no extra flags) | parses and validates the file; all requirements already satisfied |

**Answer to "pip or uv?"**

- The lock file **is consumable by plain pip** — verified end-to-end on Linux/CPython 3.12 with pip
  26.3.1, hash checking enabled, `pip check` clean, tests green.
- **uv remains the documented and recommended installer** because it is the tool that produced the lock,
  it skips already-satisfied packages cheaply, and `uv pip sync` reproduces the environment exactly
  (removing extras) rather than merging into whatever is already installed.
- Recommended usage: `requirements.txt` + `pip install -r requirements.txt` for a normal local setup;
  `requirements.lock` + `uv pip sync` when an exact, reproducible environment is required.

### 4.3 Windows applicability

The Windows installation itself was executed on the project owner's machine and is recorded in §4.5. Two
independent checks therefore support Windows use:

1. **Structural check (sandbox, against PyPI metadata for every locked version):**

| Check | Result |
|---|---|
| Windows-applicable packages | **89** (every locked package without a `sys_platform == 'linux'` marker) |
| Of those, native Windows wheels | 22 — for **all 22** the win_amd64/cp312 (or abi3/py3-none-win) wheel hash is present in `requirements.lock` |
| Of those, pure-Python (`*-none-any`) packages | 67 — the same file is used on Windows |
| Windows-applicable packages with no covered hash | **0** |
| Linux-only packages | the 17 CUDA/triton entries listed in §3 — correctly marker-guarded, so they are not requested on Windows |

2. **Actual Windows installation (owner's machine):** `uv pip sync` installed the lock successfully, the
   marker-guarded Linux-only packages were correctly excluded, and the suite passed — see §4.5.

The structural check explains *why* the Windows install works (complete hash coverage for the 89
applicable packages); it is no longer the only evidence.

### 4.4 CUDA PyTorch override — separate from the lock

The lock pins `torch==2.9.1` but resolves it from PyPI, which is **not** the GPU-enabled distribution for
this use case. GPU-enabled PyTorch is installed from the PyTorch CUDA index as an explicit, additional
step:

```powershell
python -m pip install --force-reinstall torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Three points must be kept distinct:

- The version (`2.9.1`) matches the lock, so the override does not conflict with the pinned version.
- The **distribution source changes** (PyTorch cu128 index instead of PyPI), which is why the command is an
  explicit override and not part of `requirements.lock`.
- Therefore: **syncing the lock alone does not produce a CUDA-capable PyTorch**, and this document does not
  claim otherwise. On the owner's machine the override was applied after the lock sync, and
  `python -m pip check` remained clean afterwards (§4.5).

For inference-only use on hosted platforms, the project already forces CPU in `src/model_loader.py`, so the
deployed path does not depend on this override.

### 4.5 Windows 3.12.10 and CUDA — verified on the project owner's machine

Executed by the project owner on the actual Windows machine; recorded here as supplied. This is the only
CUDA/GPU evidence in this document.

**Machine and environment (as reported):**

| Item | Value |
|---|---|
| OS | Windows, 64-bit |
| Python | 3.12.10 |
| Virtual environment | `D:\AIProjects\.venvs\netguard-phase5` (isolated) |
| Installer | uv 0.13.14 |
| Commit tested | `fcbc52df91b5dfa8c103e55b3645f84b9243140a` |

**Step 1 — universal lockfile installation (PyPI build):**

```powershell
uv pip sync --python D:\AIProjects\.venvs\netguard-phase5\Scripts\python.exe requirements.lock
```

| Check | Result |
|---|---|
| `uv pip sync requirements.lock` | **successful** |
| Packages installed | **89 Windows-applicable packages** |
| Marker-guarded Linux-only dependencies (17 CUDA/triton entries, §3) | **correctly excluded** on Windows |
| `python -m pip check` | `No broken requirements found.` |
| `python -m pytest -q` | **34 passed**, 14 non-fatal Matplotlib/Pyparsing deprecation warnings |

**Step 2 — explicit CUDA override and re-verification (separate from the lock):**

```powershell
python -m pip install --force-reinstall torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

| Check | Result |
|---|---|
| PyTorch version after override | `2.9.1+cu128` |
| `torch.cuda.is_available()` | **True** |
| `torch.version.cuda` | `12.8` |
| GPU detected | NVIDIA GeForce RTX 5080 |
| GPU execution | matrix multiplication on a 3000 × 3000 tensor completed successfully on `cuda:0` |
| `python -m pip check` | still `No broken requirements found.` |
| `python -m pytest -q` | **34 passed** in 2.89 s |

**Interpretation, stated narrowly.** This verifies that the lock installs and the suite passes on Windows
with CPython 3.12.10, and that the separate cu128 override yields a CUDA-capable PyTorch that can execute a
real GPU operation on this machine. It does **not** reproduce the Phase 2/3 training runs, does not
re-benchmark inference latency, and does not measure GPU training throughput. No OS build number, driver
version, CUDA toolkit component version, RAM figure or performance number is recorded here because none
was supplied with the verification.

## 5. Environment evidence that exists inside the repository

Recorded by the training scripts in the tracked reports (these are the only machine-written environment
facts in the repo):

| Artifact | Field | Value |
|---|---|---|
| `reports/metrics.json` | `execution.xgboost_device` | `cuda` |
| `reports/metrics.json` | `execution.lightgbm_device` | `cpu` |
| `reports/metrics.json` | `execution.search_jobs` | `1` |
| `reports/metrics.json` | `execution.xgboost_threads` / `lightgbm_threads` | `4` / `4` |
| `reports/phase3_comparison.json` | `device` | `cuda` |

**Still not recorded anywhere in the repository:** Python patch version at training time, PyTorch/XGBoost
build strings at training time, CUDA toolkit and GPU driver versions, a `pip freeze` dump, or any per-run
GPU telemetry.

Status of the remaining machine details, kept separate on purpose:

| Detail | Status |
|---|---|
| GPU model (NVIDIA GeForce RTX 5080) | **Confirmed by the owner's Phase 5 verification run** (§4.5). This is a *verification-time* fact for the Python 3.12.10 environment; it is not an artifact from the Phase 2/3 training runs, whose GPU model was never written into a report. |
| `torch 2.9.1+cu128`, `torch.version.cuda == 12.8` | **Confirmed by the owner's Phase 5 verification run** (§4.5) for that environment. |
| GPU driver version, OS build number, RAM | **Not supplied and not invented here.** RAM (32 GB) and XGBoost `USE_CUDA=True` come only from the narrative in `PROJECT_HANDOFF.md` and remain **user-reported**, not artifacts. |

The sandbox additionally reproduced the project's own environment metadata checks: `xgboost 3.4.1` installs
and imports on 3.12; `torch 2.9.1` installs and imports; `import torch` reports `version.cuda == 12.8`
even on a GPU-less host.

## 6. Test and compile checks run for Phase 5

| Command | Platform | Result |
|---|---|---|
| `python -m pytest -q` (uv lock env) | Linux sandbox, 3.12.9 | 34 passed |
| `python -m pytest -q` (pip lock env) | Linux sandbox, 3.12.9 | 34 passed |
| `python -m py_compile src/*.py src/models/*.py app/*.py app/pages/*.py` | Linux sandbox, 3.12.9 | exit 0 |
| `uv pip check` / `pip check` | Linux sandbox, 3.12.9 | clean in both lock environments |
| `uv pip sync requirements.lock` | Windows, 3.12.10 (owner) | 89 packages installed; 17 Linux-only packages excluded |
| `python -m pytest -q` (before CUDA override) | Windows, 3.12.10 (owner) | 34 passed, 14 non-fatal deprecation warnings |
| `python -m pip check` (before and after CUDA override) | Windows, 3.12.10 (owner) | `No broken requirements found.` both times |
| `python -m pytest -q` (after cu128 override) | Windows, 3.12.10 (owner) | 34 passed in 2.89 s |
| CUDA availability and GPU matmul (3000 × 3000 on `cuda:0`) | Windows, 3.12.10 (owner) | `True`, completed |
| `git diff --stat` review | — | documentation-only change; no source, schema, dataset, artifact or lockfile changes |

## 7. Remaining gaps and how to close them

1. ~~**Windows + CUDA verification (user machine).**~~ **Closed** — executed by the project owner on
   Windows with CPython 3.12.10 and recorded in §4.5: lock sync succeeded (89 packages, Linux-only excluded),
   `pip check` clean before and after the cu128 override, 34 tests passed in both cases,
   `torch.cuda.is_available()` is `True`, `torch.version.cuda` is `12.8`, an RTX 5080 was detected, and a
   3000 × 3000 GPU matrix multiplication completed on `cuda:0`.
2. **Capture the environment for the record (optional, still open).** No `pip freeze` dump, GPU driver
   version, OS build or `nvidia-smi` output has been supplied, so none is recorded here. If a durable record
   is wanted, run `python -m pip freeze` and `nvidia-smi` on the Windows machine and attach the output.
3. **Re-resolve the lock deliberately (optional, still open).** If the owner's local environment must be
   byte-identical to a future install, run the §3 generation command on the Windows machine with
   `--python-version 3.12`, review the diff and re-verify.
4. **Documentation follow-up outside this file.** `PROJECT_HANDOFF.md` (§1, §4, §9, §10) and the root
   `README.md` status block still describe Windows and CUDA as pending, because this revision was scoped to
   `reports/environment.md` only. They should be refreshed in a separate documentation change to point at
   §4.5 of this report.
