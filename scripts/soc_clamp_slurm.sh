#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mode="$1"
case "$mode" in
    teacher) module=bridge_soc.evaluate_teacher ;;
    train|smoke) module=bridge_soc.train ;;
    *) echo 'Expected teacher, train, or smoke' >&2; exit 2 ;;
esac
shift
checkout="${SOC_CHECKOUT:-/workspace/runs/.soc-code}"
cat "${checkout/#\/workspace/$PWD}/soc_revision.txt"
launcher=(
    apptainer exec --nv --bind "$PWD:/workspace" --pwd /workspace
    /trinity/home/ajnaz.gibadullin/sif_containers/es-bench.sif
    env "PYTHONPATH=$checkout/src:/workspace/runs/soc/.pilot-deps"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
)
if [[ "$mode" == teacher ]]; then
    set -- "$@" --output "${SOC_TEACHER_OUTPUT:-runs/soc/abm_clamp_b100_n100/shared}"
fi
if [[ "$mode" == teacher && "${SOC_SMOKE_CONFIG:-}" ]]; then
    srun "${launcher[@]}" .venv/bin/python -m "$module" --config "$@"
    module=bridge_soc.train
    set -- "$SOC_SMOKE_CONFIG" --smoke-output runs/soc/abm_clamp_b100_n100/smoke
fi
exec srun "${launcher[@]}" bash -c '
    hostname
    nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv
    exec .venv/bin/python -m "$@"
' soc "$module" --config "$@"
