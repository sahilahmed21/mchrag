#!/bin/bash
# par.sh out.jsonl data emb ids wk spec... : run bench specs in parallel, one thread each
W=${WORK:?set WORK to a folder holding v3/ d3/ exp/ m/}; V=${PY:-python}
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false; cd $W/v3; out=$1; d=$2; e=$3; i=$4; wk=$5; shift 5
printf '%s\n' "$@" | xargs -P 9 -I{} sh -c "$V bench.py $d $e $i '{}' $wk 2>&1 | tail -1" >> $out
