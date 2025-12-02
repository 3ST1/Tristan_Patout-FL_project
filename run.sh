#!/bin/bash

set -e

N_TOTAL_CLIENTS=${1:-5}
N_MALICIOUS_CLIENTS=${2:-0}
DATA_SPLIT=${3:-"iid"}
LOCAL_EPOCHS=${4:-1}
NUM_ROUNDS=${5:-10}
ATTACK_TYPE=${6:-"model_poisoning"}
DEFENSE=${7:-"fedavg"}
OUTDIR=${8:-"./logs"}
TRIM_RATIO=${9:-0.1}

echo "$OUTDIR"

# Create logs directory with timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOGS_DIR="${OUTDIR}/${TIMESTAMP}_n${N_TOTAL_CLIENTS}_mal${N_MALICIOUS_CLIENTS}_${DATA_SPLIT}_${DEFENSE}"
mkdir -p "$LOGS_DIR"

echo "------------------------------------------"
echo "Configuration:"
echo "  Total clients: $N_TOTAL_CLIENTS"
echo "  Malicious clients: $N_MALICIOUS_CLIENTS"
echo "  Data split: $DATA_SPLIT"
echo "  Local epochs: $LOCAL_EPOCHS"
echo "  Num rounds: $NUM_ROUNDS"
echo "  Attack type: $ATTACK_TYPE"
echo "  Defense: $DEFENSE"
if [ "$DEFENSE" = "fedtrimmedavg" ]; then
    echo "  Trim ratio: $TRIM_RATIO"
fi
echo "  Logs directory: $LOGS_DIR"
echo "------------------------------------------"

N_BENIGN_CLIENTS=$((N_TOTAL_CLIENTS - N_MALICIOUS_CLIENTS))
# echo "  Honest clients: $N_BENIGN_CLIENTS"

# Cleanup function
cleanup() {
    echo ""
    echo "Cleaning up processes..."
    pkill -f "python server.py" 2>/dev/null || true
    pkill -f "python client.py" 2>/dev/null || true
    pkill -f "python client_mal.py" 2>/dev/null || true
    sleep 2
}

trap cleanup EXIT INT TERM

cleanup

# startq server with the specified defense
echo "Starting server with defense: $DEFENSE..."
if [ "$DEFENSE" = "fedtrimmedavg" ]; then
    python server.py \
        --round $NUM_ROUNDS \
        --defense $DEFENSE \
        --trim_ratio $TRIM_RATIO \
        > "${LOGS_DIR}/server_output.log" 2>&1 &
else
    python server.py \
        --round $NUM_ROUNDS \
        --defense $DEFENSE \
        > "${LOGS_DIR}/server_output.log" 2>&1 &
fi

SERVER_PID=$!

echo "Waiting for server to start (PID: $SERVER_PID)..."
# Wait for server to be ready on port 8080
for i in {1..30}; do
    if lsof -Pi :8080 -sTCP:LISTEN -t >/dev/null 2>&1; then
        echo "Server is ready!"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "X Server failed to start within 30s"
        cat "${LOGS_DIR}/server_output.log"
        exit 1
    fi
    sleep 1
done

# just to be sure 
sleep 1

# Start honest clients 2s interval 
if [ $N_BENIGN_CLIENTS -gt 0 ]; then
    echo "Starting $N_BENIGN_CLIENTS client(s)..."
    for i in $(seq 0 $((N_BENIGN_CLIENTS - 1))); do
        echo "  Starting client $i..."
        python client.py \
            --node_id $i \
            --n $N_TOTAL_CLIENTS \
            --data_split $DATA_SPLIT \
            --local_epochs $LOCAL_EPOCHS \
            > "${LOGS_DIR}/client_${i}_output.log" 2>&1 &
        sleep 2
    done
fi

# Start malicious clients 2s interval
if [ $N_MALICIOUS_CLIENTS -gt 0 ]; then
    echo "Starting $N_MALICIOUS_CLIENTS malicious client(s)..."
    for i in $(seq $N_BENIGN_CLIENTS $((N_TOTAL_CLIENTS - 1))); do
        echo "  Starting malicious client $i..."
        python client_mal.py \
            --node_id $i \
            --n $N_TOTAL_CLIENTS \
            --data_split $DATA_SPLIT \
            --local_epochs $LOCAL_EPOCHS \
            --attack_type $ATTACK_TYPE \
            > "${LOGS_DIR}/client_mal_${i}_output.log" 2>&1 &
        sleep 2
    done
fi

echo ""
echo "All processes started. Waiting for server to complete..."
echo "Server PID: $SERVER_PID"
echo ""

# Wait for server to complete
wait $SERVER_PID
SERVER_EXIT=$?

echo ""
echo "Server completed with exit code: $SERVER_EXIT"

# We create a summary file
cat > "${LOGS_DIR}/experiment_summary.txt" << EOF
Experiment Summary:
Date: $(date)
Configuration:
- Total clients: $N_TOTAL_CLIENTS
- Malicious clients: $N_MALICIOUS_CLIENTS
- Data split: $DATA_SPLIT
- Local epochs: $LOCAL_EPOCHS
- Num rounds: $NUM_ROUNDS
- Attack type: $ATTACK_TYPE
- Defense: $DEFENSE
- Trim ratio (if using fedtrimmedavg): $TRIM_RATIO

Server exit code: $SERVER_EXIT

Logs location: $LOGS_DIR
EOF

# Ensure for clients to finish
sleep 2

echo "Experiment completed!"
echo "Logs saved in: $LOGS_DIR"
exit $SERVER_EXIT