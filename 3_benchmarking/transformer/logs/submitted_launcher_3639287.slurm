#!/bin/bash
#SBATCH --job-name=ecg_transformer
#SBATCH --account=MCB25081
#SBATCH --partition=gpu-a100-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --propagate=NONE
#SBATCH --chdir=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer
#SBATCH --output=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/logs/job_%j.log
#SBATCH --error=/work/11260/jiafeng24/ML.course/transformer.EEG/3_benchmarking/transformer/logs/job_%j.err

# Configure the EXISTING mosaic on a CPU allocation:
# sbatch -p development -t 00:30:00 --job-name=mosaic_gpu_setup run_transformer_benchmark.slurm --configure-gpu
# GPU validation only: sbatch run_transformer_benchmark.slurm --check-only
# GPU training/resume: sbatch run_transformer_benchmark.slurm [--resume]
# Restore: sbatch -p development -t 00:30:00 run_transformer_benchmark.slurm --restore-env /absolute/backup/directory
set -Eeuo pipefail
ECG_PROJECT=/work/11260/jiafeng24/ML.course/transformer.EEG
ECG_ROOT="$ECG_PROJECT/3_benchmarking/transformer"
ECG_DATA="$ECG_PROJECT/data_normalized_500hz"
ECG_CONDA_ROOT=/work/11260/jiafeng24/miniconda3
ECG_PREFIX="$ECG_CONDA_ROOT/envs/mosaic"
ECG_PYTHON="$ECG_PREFIX/bin/python"
ECG_JOB="${SLURM_JOB_ID:-manual-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
ECG_THREADS="${SLURM_CPUS_PER_TASK:-8}"
ECG_MODE=train
ECG_RESTORE=
ECG_RESUME=()
if [[ $# -gt 0 ]]; then
    case "$1" in
        --configure-gpu|--check-only) ECG_MODE="${1#--}"; shift ;;
        --resume) ECG_RESUME=(--resume); shift ;;
        --restore-env) ECG_MODE=restore-env; ECG_RESTORE="${2:?Missing backup directory}"; shift 2 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
fi
[[ $# -eq 0 ]] || { echo 'Unexpected extra launcher arguments.' >&2; exit 2; }
cd "$ECG_ROOT"
mkdir -p logs
exec > >(tee -a "logs/launcher_${ECG_JOB}.log") 2>&1
trap 'ECG_STATUS=$?; printf "END_UTC=%s EXIT_CODE=%s JOB_ID=%s\n" "$(date -u +%FT%TZ)" "$ECG_STATUS" "$ECG_JOB"' EXIT
trap 'printf "ERROR_UTC=%s LINE=%s COMMAND=%s\n" "$(date -u +%FT%TZ)" "$LINENO" "$BASH_COMMAND" >&2' ERR
printf 'START_UTC=%s JOB_ID=%s NODE=%s MODE=%s\n' "$(date -u +%FT%TZ)" "$ECG_JOB" "$(hostname)" "$ECG_MODE"
printf 'INPUT=%s OUTPUT=%s PREFIX=%s CPU_THREADS=%s PARTITION=%s\n' "$ECG_DATA" "$ECG_ROOT/results/seed42" "$ECG_PREFIX" "$ECG_THREADS" "${SLURM_JOB_PARTITION:-none}"
printf 'INHERITED_PYTHONPATH=%q\nINHERITED_PYTHONHOME=%q\nINHERITED_LD_LIBRARY_PATH=%q\n' "${PYTHONPATH-}" "${PYTHONHOME-}" "${LD_LIBRARY_PATH-}"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PIP_CACHE_DIR="$ECG_ROOT/logs/pip_cache" PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS="$ECG_THREADS" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$ECG_THREADS" NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XLA_PYTHON_CLIENT_PREALLOCATE=false
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Submit through Slurm; do not install or train on a login node.' >&2; exit 2; }
# Activate mosaic itself; never load a system CUDA module.
set +u
source "$ECG_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ECG_PREFIX"
set -u
printf 'AFTER_ACTIVATION_PYTHONPATH=%q\nAFTER_ACTIVATION_PYTHONHOME=%q\nAFTER_ACTIVATION_LD_LIBRARY_PATH=%q\n' "${PYTHONPATH-}" "${PYTHONHOME-}" "${LD_LIBRARY_PATH-}"
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
[[ "$CONDA_PREFIX" == "$ECG_PREFIX" ]]
[[ "$(command -v python)" == "$ECG_PYTHON" ]]
set -x
uname -a
scontrol show job "$SLURM_JOB_ID"
ECG_SNAPSHOT=(run_transformer_benchmark.slurm run_transformer_benchmark.py README.md reference/transformer.py reference/PROVENANCE.md)
tar -czf "logs/code_${ECG_JOB}.tar.gz" "${ECG_SNAPSHOT[@]}"
sha256sum "logs/code_${ECG_JOB}.tar.gz" "${ECG_SNAPSHOT[@]}"

if [[ "$ECG_MODE" == configure-gpu || "$ECG_MODE" == restore-env ]]; then
    "$ECG_PYTHON" - "$ECG_MODE" "$ECG_PREFIX" "$ECG_ROOT" "$ECG_JOB" "$ECG_RESTORE" "$ECG_CONDA_ROOT/bin/conda" <<'PY'
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
from packaging.requirements import Requirement

mode, prefix_arg, root_arg, job, restore_arg, conda = sys.argv[1:]
prefix, root = Path(prefix_arg).resolve(), Path(root_arg)
assert Path(sys.prefix).resolve() == prefix, (sys.prefix, prefix)
target_torch, target_jax = '2.8.0+cu126', '0.10.2'
index = 'https://download.pytorch.org/whl/cu126'
allowed = {'torch', 'triton', 'nvidia-cublas-cu12', 'nvidia-cuda-cupti-cu12',
           'nvidia-cuda-nvrtc-cu12', 'nvidia-cuda-runtime-cu12', 'nvidia-cudnn-cu12',
           'nvidia-cufft-cu12', 'nvidia-curand-cu12', 'nvidia-cusolver-cu12',
           'nvidia-cusparse-cu12', 'nvidia-nccl-cu12', 'nvidia-nvjitlink-cu12',
           'nvidia-cusparselt-cu12', 'nvidia-nvtx-cu12', 'nvidia-cufile-cu12'}

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def normalized(name):
    return re.sub(r'[-_.]+', '-', name).lower()

def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)

def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()

def run(arguments, log, acceptable=(0,)):
    print('COMMAND_UTC=' + now() + ' ' + shlex.join(map(str, arguments)), flush=True)
    with Path(log).open('w') as stream:
        result = subprocess.run(list(map(str, arguments)), stdout=stream, stderr=subprocess.STDOUT, text=True)
    print(Path(log).read_text(), end='', flush=True)
    print('COMMAND_EXIT=' + str(result.returncode), flush=True)
    if result.returncode not in acceptable:
        raise RuntimeError('Command failed, exit=' + str(result.returncode) + ', log=' + str(log))
    return result.returncode

def inventory():
    result = {}
    for dist in metadata.distributions():
        name = normalized(dist.metadata['Name'])
        if name in result:
            raise RuntimeError('Duplicate distribution metadata: ' + name)
        result[name] = dist.version
    return dict(sorted(result.items()))

def pip_check(path):
    run([sys.executable, '-m', 'pip', 'check'], path, acceptable=(0, 1))
    return sorted(line.strip() for line in Path(path).read_text().splitlines()
                  if line.strip() and line.strip() != 'No broken requirements found.')

def safe_path(path):
    path = Path(os.path.abspath(path))
    path.relative_to(prefix)
    path.resolve().relative_to(prefix)
    return path

def restore(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'backup.json').read_text())
    assert manifest['prefix'] == str(prefix), 'Backup belongs to another environment'
    assert set(manifest['planned_versions']) <= allowed, 'Unapproved package in backup plan'
    archive_path = directory / 'environment_files.tar.gz'
    assert digest(archive_path) == manifest['archive_sha256'], 'Backup checksum mismatch'
    restore_log = directory / ('restore_' + job + '_' + dt.datetime.now().strftime('%Y%m%dT%H%M%S'))
    restore_log.mkdir(exist_ok=False)
    uninstall_status = run([sys.executable, '-m', 'pip', 'uninstall', '-y', *manifest['planned_versions']],
                           restore_log / 'uninstall.log', acceptable=tuple(range(256)))
    def verified_member(member, destination):
        if member.name.startswith('/') or '..' in Path(member.name).parts:
            raise RuntimeError('Unsafe archive member: ' + member.name)
        safe_path(prefix / member.name)
        if member.issym():
            target = Path(member.linkname)
            safe_path(target if target.is_absolute() else (prefix / member.name).parent / target)
        if member.islnk():
            safe_path(prefix / member.linkname)
        if not (member.isfile() or member.issym() or member.islnk() or member.isdir()):
            raise RuntimeError('Unsupported archive member: ' + member.name)
        return member
    with tarfile.open(archive_path, 'r:gz') as archive:
        archive.extractall(prefix, filter=verified_member)
    actual = inventory()
    write(restore_log / 'versions_after_restore.json', actual)
    differences = {name: [manifest['before'].get(name), actual.get(name)]
                   for name in set(manifest['before']) | set(actual)
                   if manifest['before'].get(name) != actual.get(name)}
    write(restore_log / 'version_diff.json', differences)
    assert not differences, 'Restore versions differ; inspect ' + str(restore_log)
    errors = pip_check(restore_log / 'pip_check.log')
    assert not set(errors) - set(manifest['pip_check_before']), 'Restore has new dependency errors'
    write(restore_log / 'restored.json', {'completed_at_utc': now(), 'job_id': job,
                                        'prefix': str(prefix), 'uninstall_exit_status': uninstall_status})
    print('MOSAIC_RESTORED=' + str(restore_log), flush=True)

if mode == 'restore-env':
    restore(restore_arg)
    sys.exit(0)

directory = root / 'logs' / ('mosaic_gpu_setup_' + job)
directory.mkdir(exist_ok=False)
before = inventory()
write(directory / 'versions_before.json', before)
run([sys.executable, '-m', 'pip', 'freeze', '--all'], directory / 'pip_freeze_before.txt')
run([conda, 'list', '--prefix', prefix, '--json'], directory / 'conda_list_before.json')
baseline = pip_check(directory / 'pip_check_before.log')
assert before.get('jax') == target_jax, 'Preserve existing JAX; unexpected installed JAX version'
constraints = directory / 'constraints.txt'
constraints.write_text(''.join(name + '==' + version + '\n' for name, version in before.items() if name not in (allowed - {'triton'})))
report_path = directory / 'dry_run_report.json'
run([sys.executable, '-m', 'pip', 'install', '--dry-run', '--report', report_path,
     '--constraint', constraints, '--extra-index-url', index,
     'torch==' + target_torch, 'jax[cuda12]==' + target_jax], directory / 'dry_run.log')
report = json.loads(report_path.read_text())
install = report.get('install', [])
planned = {normalized(item['metadata']['name']): item['metadata']['version'] for item in install}
assert len(planned) == len(install), 'Duplicate packages in resolver plan'
assert set(planned) <= allowed, 'Resolver proposes unapproved changes: ' + str(set(planned) - allowed)
assert set(planned) - set(before) <= {'triton', 'nvidia-curand-cu12', 'nvidia-cusparselt-cu12', 'nvidia-nvtx-cu12', 'nvidia-cufile-cu12'}, 'Unexpected newly installed package'
assert planned.get('torch', before.get('torch')) == target_torch, 'Incorrect planned torch version'
if 'triton' in planned:
    assert planned['triton'] == '3.4.0', 'Only triton 3.4.0 is approved'
# Shared-library changes must exactly match the selected torch wheel requirements.
torch_items = [item for item in install if normalized(item['metadata']['name']) == 'torch']
torch_requirements = (torch_items[0]['metadata'].get('requires_dist', []) if torch_items
                      else metadata.requires('torch') or [])
fixed = {}
for text in torch_requirements:
    requirement = Requirement(text)
    if requirement.marker is not None and not requirement.marker.evaluate():
        continue
    name = normalized(requirement.name)
    exact = [spec.version for spec in requirement.specifier if spec.operator == '==' and '*' not in spec.version]
    if name in allowed - {'torch'}:
        assert len(exact) == 1, 'Torch requirement is not exactly pinned: ' + text
        fixed[name] = exact[0]
for name, version in planned.items():
    if name != 'torch':
        assert fixed.get(name) == version, 'Change does not match the torch wheel pin: ' + name
write(directory / 'approved_plan.json', {'planned_versions': planned, 'before': before,
                                        'torch_dependency_pins': fixed, 'approved_at_utc': now()})

if planned:
    backup_files, missing_files = set(), []
    for name in planned:
        if name not in before:
            continue
        dist = metadata.distribution(name)
        assert dist.read_text('RECORD') is not None and dist.files is not None, 'No RECORD for ' + name
        for entry in dist.files:
            path = safe_path(dist.locate_file(entry))
            if path.exists() or path.is_symlink():
                assert not path.is_dir(), 'Unexpected directory in RECORD: ' + str(path)
                backup_files.add(str(path.relative_to(prefix)))
            else:
                missing_files.append(str(path.relative_to(prefix)))
    if 'torch' in planned and (prefix / 'bin' / 'torchrun').exists():
        backup_files.add(str(safe_path(prefix / 'bin' / 'torchrun').relative_to(prefix)))
    (directory / 'backup_files.txt').write_text(''.join(name + '\n' for name in sorted(backup_files)))
    archive_path = directory / 'environment_files.tar.gz'
    with tarfile.open(archive_path, 'w:gz', dereference=False, compresslevel=1) as archive:
        for name in sorted(backup_files):
            archive.add(safe_path(prefix / name), arcname=name, recursive=False)
    write(directory / 'backup.json', {'prefix': str(prefix), 'before': before, 'planned_versions': planned,
                                     'pip_check_before': baseline, 'files': len(backup_files),
                                     'missing_record_files': missing_files, 'archive_sha256': digest(archive_path),
                                     'created_at_utc': now(), 'job_id': job})
    print('RESTORE_COMMAND=' + shlex.join(['sbatch', '-p', 'development', '-t', '00:30:00',
          str(root / 'run_transformer_benchmark.slurm'), '--restore-env', str(directory)]), flush=True)
    try:
        # Execute exactly the reviewed plan, without a second dependency resolution.
        run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--upgrade', '--report',
             directory / 'install_report.json', '--extra-index-url', index,
             *[name + '==' + version for name, version in sorted(planned.items())]], directory / 'install.log')
        after = inventory()
        changes = {name: [before.get(name), after.get(name)] for name in set(before) | set(after)
                   if before.get(name) != after.get(name)}
        write(directory / 'version_diff.json', changes)
        assert set(changes) <= set(planned), 'Installation changed an unplanned package'
        assert all(after.get(name) == version for name, version in planned.items()), 'Planned version was not installed'
        errors = pip_check(directory / 'pip_check_after.log')
        assert not set(errors) - set(baseline), 'Installation introduced dependency errors'
    except BaseException as error:
        write(directory / 'installation_failed.json', {'failed_at_utc': now(), 'error': repr(error), 'job_id': job})
        print('INSTALLATION_FAILED: restoring only approved package changes', flush=True)
        try:
            restore(directory)
        except BaseException as restore_error:
            write(directory / 'automatic_restore_failed.json', {'error': repr(restore_error), 'at_utc': now()})
            raise RuntimeError('Install and automatic restore failed; backup=' + str(directory)) from restore_error
        raise
else:
    after = before
    write(directory / 'version_diff.json', {})
    errors = pip_check(directory / 'pip_check_after.log')
    assert not set(errors) - set(baseline), 'Dependency status changed unexpectedly'
    print('ALREADY_CONFIGURED: no package installation required', flush=True)
write(directory / 'versions_after.json', after)
run([sys.executable, '-m', 'pip', 'freeze', '--all'], directory / 'pip_freeze_after.txt')
run([conda, 'list', '--prefix', prefix, '--json'], directory / 'conda_list_after.json')
assert after['torch'] == target_torch and after['jax'] == target_jax
marker = {'completed_at_utc': now(), 'job_id': job, 'prefix': str(prefix), 'setup_directory': str(directory),
          'versions': after, 'protected_packages_unchanged': True, 'new_pip_check_errors': [],
          'gpu_runtime_validation': 'pending GPU allocation; installation does not establish GPU usability'}
write(directory / 'configured.json', marker)
write(root / 'logs' / 'mosaic_gpu_configuration.json', marker)
print('MOSAIC_GPU_PACKAGES_CONFIGURED=' + str(directory), flush=True)
PY
    echo 'ENVIRONMENT_OPERATION_COMPLETE=1; PRODUCTION_TRAINING_PERFORMED=0'
    exit 0
fi

nvidia-smi
"$ECG_PYTHON" -m pip freeze --all > "logs/environment_${ECG_JOB}.txt"
# Separate process: JAX releases its CUDA context/allocations before PyTorch.
"$ECG_PYTHON" - <<'PY'
import importlib.metadata as m
import json
from pathlib import Path
import jax
import jax.numpy as jnp
assert m.version('jax') == '0.10.2'
gpus = [device for device in jax.devices() if device.platform == 'gpu']
assert gpus, 'JAX GPU unavailable in the existing mosaic environment'
with jax.default_device(gpus[0]):
    matrix = jnp.ones((64, 64), dtype=jnp.float32)
    product = jax.jit(lambda x: x @ x)(matrix).block_until_ready()
    assert bool(jnp.allclose(product, 64))
    spectrum = jax.jit(jnp.fft.rfft)(jnp.arange(1024, dtype=jnp.float32)).block_until_ready()
    assert bool(jnp.isfinite(spectrum).all())
    inputs = jnp.ones((2, 32, 32, 16), dtype=jnp.float32)
    weights = jnp.ones((3, 3, 16, 32), dtype=jnp.float32) / 144
    def convolution(w):
        return jax.lax.conv_general_dilated(inputs, w, (1, 1), 'SAME',
                                           dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
    outputs = jax.jit(convolution)(weights).block_until_ready()
    gradient = jax.jit(jax.grad(lambda w: jnp.square(convolution(w)).mean()))(weights).block_until_ready()
    assert outputs.shape == (2, 32, 32, 32) and bool(jnp.isfinite(outputs).all())
    assert bool(jnp.isfinite(gradient).all()) and bool(jnp.any(gradient != 0))
libraries = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                    if any(name in line for name in ('libcudnn', 'libcufft', 'libcublas'))})
assert any('libcudnn' in library for library in libraries), 'JAX convolution did not load cuDNN'
print('JAX_GPU_SANITY=' + json.dumps({'passed': True, 'jax': jax.__version__, 'jaxlib': m.version('jaxlib'),
      'devices': list(map(str, gpus)), 'checks': ['matmul', 'FFT', 'jit convolution', 'gradient'],
      'loaded_cuda_libraries': libraries}), flush=True)
PY
"$ECG_PYTHON" - <<'PY'
import sys, platform, json, importlib.metadata as m
import torch
assert torch.__version__ == '2.8.0+cu126', torch.__version__
assert torch.version.cuda == '12.6', torch.version.cuda
assert torch.cuda.is_available(), 'PyTorch CUDA unavailable'
assert torch.cuda.is_bf16_supported(including_emulation=False), 'Native BF16 unavailable'
actual = {p:m.version(p) for p in ['torch','jax','jaxlib','numpy','scikit-learn','scipy','matplotlib']}
print('TORCH_GPU_SANITY=' + json.dumps({'passed': True, 'python':sys.version, 'executable':sys.executable,
      'platform':platform.platform(), 'packages':actual, 'torch_cuda':torch.version.cuda,
      'cudnn':torch.backends.cudnn.version(), 'gpu':torch.cuda.get_device_name(0),
      'compute_capability':torch.cuda.get_device_capability(0), 'native_bf16':True}), flush=True)
PY
ECG_COMMAND=("$ECG_PYTHON" -u "$ECG_ROOT/run_transformer_benchmark.py" --data-dir "$ECG_DATA" --reference "$ECG_ROOT/reference/transformer.py" --output-dir "$ECG_ROOT/results/seed42" --device cuda --precision bf16 --batch-size 64 --epochs 100 --patience 12 --min-delta 0.0001 --seed 42 --workers 0 --threads "$ECG_THREADS" --bootstrap 1000)
"${ECG_COMMAND[@]}" --self-test
"${ECG_COMMAND[@]}" --smoke-test --benchmark-batch
if [[ "$ECG_MODE" == check-only ]]; then
    echo 'MOSAIC_GPU_CHECK_COMPLETE=1; PRODUCTION_TRAINING_PERFORMED=0'
    exit 0
fi
"${ECG_COMMAND[@]}" "${ECG_RESUME[@]}"
