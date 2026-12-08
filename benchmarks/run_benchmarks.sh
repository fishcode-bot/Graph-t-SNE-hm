#!/usr/bin/env bash
set -euo pipefail

mkdir -p benchmarks/plots results

OUT_CSV="benchmarks/raw_timings.csv"
THREADS_LIST="${THREADS_LIST:-1 2}"

echo "graph,L,impl,threads,beta_s,attraction_s,centers_s,bh_repulsion_s,assemble_s,total_s,Z_rel_err,Frep_rel_err" > "$OUT_CSV"

DATASETS=(
    "data/k49_norm_10NN:7"
    "data/com-Amazon:8"
    "data/coPapersDBLP:9"
)

run_case() {
    local impl="$1"
    local threads="$2"
    local base="$3"
    local L="$4"
    local gname
    gname=$(basename "$base")

    local out=""
    case "$impl" in
        seq)
            out=$(./tsne_seq "$base" "$L")
            ;;
        pthreads)
            out=$(PTHREAD_NUM_THREADS="$threads" ./tsne_pthreads "$base" "$L")
            ;;
        omp)
            out=$(OMP_NUM_THREADS="$threads" ./tsne_omp "$base" "$L")
            ;;
        cilk)
            out=$(CILK_NWORKERS="$threads" ./tsne_cilk "$base" "$L")
            ;;
    esac

    local beta_t attr_t com_t bh_t asm_t z_err frep_err total_t
    beta_t=$(echo "$out" | awk '/^beta time:/ {print $3}')
    attr_t=$(echo "$out" | awk '/^attraction time:/ {print $3}')
    com_t=$(echo "$out" | awk '/^centers of mass time:/ {print $5}')
    bh_t=$(echo "$out" | awk '/^BH repulsion time:/ {print $4}')
    asm_t=$(echo "$out" | awk '/^assemble time:/ {print $3}')
    z_err=$(echo "$out" | awk -F'rel error = ' '/^Z_bh =/ {print $2}')
    frep_err=$(echo "$out" | awk '/^Frep_bh rel error vs ref:/ {print $6}')

    total_t=$(awk -v a="$beta_t" -v b="$attr_t" -v c="$com_t" -v d="$bh_t" -v e="$asm_t" \
        'BEGIN {printf "%.6f", a+b+c+d+e}')

    echo "$gname,$L,$impl,$threads,$beta_t,$attr_t,$com_t,$bh_t,$asm_t,$total_t,$z_err,$frep_err" >> "$OUT_CSV"
    printf "[%-8s | T=%s] %-14s (L=%s) -> total: %ss (BH: %ss, Z_err: %s)\n" \
        "$impl" "$threads" "$gname" "$L" "$total_t" "$bh_t" "$z_err"
}

for entry in "${DATASETS[@]}"; do
    base="${entry%%:*}"
    L="${entry##*:}"

    run_case "seq" "1" "$base" "$L"

    for t in $THREADS_LIST; do
        run_case "pthreads" "$t" "$base" "$L"
        run_case "omp" "$t" "$base" "$L"
        run_case "cilk" "$t" "$base" "$L"
    done
done

echo "Saved raw timings to $OUT_CSV"
