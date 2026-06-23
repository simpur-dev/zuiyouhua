#!/bin/bash
# run_exp.sh - 简化 BP 实验启动脚本
#
# 用法:
#   ./run_exp.sh <group>
#   ./run_exp.sh all
#
# 参数:
#   <group>  : A B C D E 或 all
#   all       : 同时运行全部 5 组实验（后台并行）

set -e

BUILD="./build/bp_mnist"
DATA_DIR="${MNIST_DIR:-data}"
OUT_DIR="results"

# 编译
build_it() {
    echo "[build] compiling..."
    make clean && make -j
    echo "[build] done"
}

# 单组运行
run_one() {
    local grp="$1"
    local epochs="$2"
    local batch="$3"
    local lr="$4"
    local hidden="$5"
    local opt="$6"

    mkdir -p "$OUT_DIR"
    local outfile="$OUT_DIR/results_${grp,,}.txt"
    echo "[${grp}] starting: hidden=$hidden optimizer=$opt lr=$lr -> $outfile"
    nohup env MNIST_DIR="$DATA_DIR" "$BUILD" train "$epochs" "$batch" "$lr" -1 "$hidden" "$opt" > "$outfile" 2>&1 &
    echo "[${grp}] PID=$! (background)"
}

# 主入口
main() {
    if [ ! -f "$BUILD" ]; then
        build_it
    fi

    mkdir -p "$OUT_DIR"

    case "$1" in
        A)
            run_one A 20 64 0.001 128 adam ;;
        B)
            run_one B 20 64 0.001 256 adam ;;
        C)
            run_one C 20 64 0.001 512 adam ;;
        D)
            run_one D 20 64 0.005 256 sgd ;;
        E)
            run_one E 20 64 0.005 512 sgd ;;
        all)
            echo "[all] launching 5 experiments in background..."
            run_one A 20 64 0.001 128 adam
            run_one B 20 64 0.001 256 adam
            run_one C 20 64 0.001 512 adam
            run_one D 20 64 0.005 256 sgd
            run_one E 20 64 0.005 512 sgd
            echo ""
            echo "[all] all 5 jobs launched. Check results with:"
            echo "      tail -f results/results_*.txt"
            echo "      grep '^\\[epoch' results/results_*.txt" ;;
        *)
            echo "Usage: $0 <A|B|C|D|E|all>"
            echo ""
            echo "  A  - h128-Adam,  lr=0.001"
            echo "  B  - h256-Adam,  lr=0.001"
            echo "  C  - h512-Adam,  lr=0.001"
            echo "  D  - h256-SGD,   lr=0.005"
            echo "  E  - h512-SGD,   lr=0.005"
            echo "  all - run all 5 groups in parallel" ;;
    esac
}

main "$@"
