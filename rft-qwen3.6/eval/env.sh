export WORK_DIR=/scratch/09059/xliaoyi/dbt-work/work
export REPO=/scratch/09059/xliaoyi/dbt-work/dbt-bench
export SFT=/scratch/09059/xliaoyi/dbt-work/dbt-bench-sft
export UV_CACHE_DIR=$WORK_DIR/uv-cache
export UV_PYTHON_INSTALL_DIR=$WORK_DIR/uv-python
export PATH=$HOME/.local/bin:$PATH
module load tacc-apptainer/1.4.1 >/dev/null 2>&1
export APPTAINER_CACHEDIR=$WORK_DIR/apptainer-cache
export APPTAINER_TMPDIR=/tmp/apptainer-tmp; mkdir -p $APPTAINER_TMPDIR
export py=$WORK_DIR/runtime/venv/bin/python
export bundle=$WORK_DIR/qwen/bundle.json
