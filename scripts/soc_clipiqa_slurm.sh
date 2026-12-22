#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
checkout="${SOC_CHECKOUT:?}"
launcher=(
    apptainer exec --nv --bind "$PWD:/workspace" --pwd /workspace
    /trinity/home/ajnaz.gibadullin/sif_containers/es-bench.sif
    env "PYTHONPATH=$checkout/src:/workspace/runs/soc/.pilot-deps"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
    .venv/bin/python
)
if [[ "$1" == teacher || "$1" == baseline ]]; then
    srun "${launcher[@]}" -c 'import torch; from bridge_soc.rewards.clipiqa import CLIPIQAReward; r=CLIPIQAReward("cuda"); x=torch.zeros(1,3,128,128,device="cuda",requires_grad=True); y=r(x,None); g,=torch.autograd.grad(y.sum(),x); assert torch.isfinite(g).all() and g.norm()>0; print("CLIP-IQA gradient norm:",g.norm().item())'
    srun "${launcher[@]}" -m bridge_soc.evaluate_teacher --config "$checkout/configs/soc/abm_clipiqa_beta_1.yaml" --validation-only \
        --output "${SOC_TEACHER_OUTPUT:-runs/soc/abm_clipiqa_n100/shared}"
else
    for beta in "$@"; do
        srun "${launcher[@]}" -m bridge_soc.train --config "$checkout/configs/soc/abm_clipiqa_beta_$beta.yaml" --skip-final-test
    done
fi
