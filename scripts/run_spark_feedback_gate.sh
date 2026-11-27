#!/usr/bin/env bash
# Usage: SPARK_HOME JAVA_HOME CANDIDATES EXECUTION REVIEWS RUN_DIR [--document-pool|--api-pool]
set -euo pipefail
if [ "$#" -lt 6 ] || [ "$#" -gt 8 ] || { [ "$#" -ge 7 ] && [ "$7" != '--document-pool' ] && [ "$7" != '--api-pool' ] && [ "$7" != '--ds1000-repair-gate' ]; } || { [ "$#" -eq 8 ] && { [ "$8" != '--parquet' ] || [ "$7" = '--ds1000-repair-gate' ]; }; }; then
  echo 'Usage: SPARK_HOME JAVA_HOME CANDIDATES EXECUTION REVIEWS RUN_DIR [--document-pool|--api-pool|--ds1000-repair-gate] [--parquet]' >&2
  exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export SPARK_HOME="$1" JAVA_HOME="$2"
candidates="$3"; execution="$4"; reviews="$5"; run="$6"
case "$run" in /*) ;; *) echo 'RUN_DIR must be an absolute Linux path' >&2; exit 2;; esac
if [ -e "$run" ]; then echo 'RUN_DIR already exists; choose a new path' >&2; exit 1; fi
if [ ! -x "$SPARK_HOME/bin/spark-submit" ] || [ ! -x "$JAVA_HOME/bin/java" ] ||
   [ ! -f "$candidates" ] || [ ! -f "$execution" ] || [ ! -f "$reviews" ]; then
  echo 'Spark, Java or input data not found' >&2; exit 1
fi
mkdir -p "$run/tmp" "$run/local" "$run/java-home" "$run/warehouse" "$run/native"
export SPARK_GUARD_RUN="$run"
/usr/bin/python3 - <<'PY'
import os
import zipfile
from pathlib import Path
jars = sorted((Path(os.environ['SPARK_HOME']) / 'jars').glob('snappy-java-*.jar'))
if len(jars) != 1:
    raise RuntimeError('Expected exactly one local snappy-java JAR')
with zipfile.ZipFile(jars[0]) as archive, (Path(os.environ['SPARK_GUARD_RUN']) / 'native/libsnappyjava.so').open('xb') as output:
    output.write(archive.read('org/xerial/snappy/native/Linux/x86_64/libsnappyjava.so'))
PY
export TMPDIR="$run/tmp" SPARK_LOCAL_IP=127.0.0.1 PYSPARK_PYTHON=/usr/bin/python3
export JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$TMPDIR -Duser.home=$run/java-home -Dorg.xerial.snappy.lib.path=$run/native -Dorg.xerial.snappy.lib.name=libsnappyjava.so"
export PYTHONDONTWRITEBYTECODE=1
job=spark_feedback_quality_gate.py
job_args=()
case "${7:-}" in
  --document-pool) job=spark_midtraining_documents.py ;;
  --api-pool) job=spark_midtraining_documents.py; job_args+=(--keep-short-signatures) ;;
  --ds1000-repair-gate) job=spark_ds1000_repair_gate.py ;;
esac
if [ "${8:-}" = '--parquet' ]; then job_args+=(--output-format parquet); fi
exec /usr/bin/python3 "$root/scripts/no_delete_exec.py" "$SPARK_HOME/bin/spark-submit" \
  --master 'local[2]' --conf "spark.local.dir=$run/local" \
  --conf "spark.sql.warehouse.dir=file://$run/warehouse" \
  --conf spark.sql.shuffle.partitions=4 --conf spark.eventLog.enabled=false \
  "$root/scripts/$job" "$candidates" "$execution" "$reviews" "$run/output" "${job_args[@]}"
