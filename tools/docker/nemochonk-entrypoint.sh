#!/bin/sh
# Mistral 5 Nano 95B-A7B (strata-nemochonk) behind Strata's API server (OpenAI and Anthropic compatible) on $PORT.
# The weights are not in the image: mount the model pack (params.json, tekken.json, the safetensors) read-only at $MODEL_DIR.
# The launch flags are the presets of the alesha-pro/Mistral-5-Nano-95B-A7B-Uncensored-Strata model card (rev 344b001), picked by the number of cards.
#
#   MODEL_DIR    the model pack                                   (default /models)
#   GPUS         1, 2, 3 or 4                                     (default: the cards the container sees)
#   CVEC         the NCV1 control vector; "off" for the stock model (default $MODEL_DIR/mistral5-nano-cvec-uncensored.ncb when it is there)
#   CVEC_SCALE   default 0.7
#   HOT          the routing profile for 1 and 2 cards; made on the first start when missing (default /data/hot)
#   CTX          context tokens (default 8704)
#   EXTRA_ARGS   more engine flags, appended as they are
#   API_KEY      the key clients send; NO_API_KEY=1 serves without one
#   PORT         default 8080
#   MODEL_NAME   the model id clients ask for (default mistral-5-nano)
set -eu
APP=/opt/strata
PY="$APP/terminal/python/bin/python3"
BIN="$APP/nemochonk/strata-nemochonk"
MODEL_DIR="${MODEL_DIR:-/models}"
DATA="${DATA:-/data}"
HOT="${HOT:-$DATA/hot}"
CTX="${CTX:-8704}"
PORT="${PORT:-8080}"
CVEC_SCALE="${CVEC_SCALE:-0.7}"
die() { printf '[X] %s\n' "$1" >&2; exit "${2:-1}"; }

[ -f "$MODEL_DIR/params.json" ] && [ -f "$MODEL_DIR/tekken.json" ] ||
  die "no model pack in $MODEL_DIR (params.json and tekken.json): mount it, e.g. -v ~/models/mistral-5-nano:/models:ro"
n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
[ "$n" -gt 0 ] || die "no NVIDIA card reaches this container (podman: --device nvidia.com/gpu=all)" 3
GPUS="${GPUS:-$n}"
[ "$GPUS" -gt 4 ] && GPUS=4
[ "$GPUS" -le "$n" ] || die "GPUS=$GPUS but the container sees $n card(s)"
if [ -z "${CVEC:-}" ] && [ -f "$MODEL_DIR/mistral5-nano-cvec-uncensored.ncb" ]; then CVEC="$MODEL_DIR/mistral5-nano-cvec-uncensored.ncb"; fi
mkdir -p "$DATA"

quant="--dense-quant q6all --stable --tp-wy 1"
common="--model $MODEL_DIR --ctx $CTX $quant"
split="--placement split --split-fast --cpu-q8 --cpu-threads 24 --chunk 256 --stage-min 128 --stage-batch 4 --vram-reserve-gb 0.50 --tp-mx-q8 0 --route-packet --split-early-cpu"

# 1 and 2 cards keep part of the experts in RAM and need a routing profile: one trace on one card (SM86_FINAL.md, "Build and inputs"), once
if [ "$GPUS" -le 2 ] && [ ! -s "$HOT" ]; then
  # the card with the most free memory: a desktop on card 0 can leave it short of the trace's 203 slots
  card=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
  echo "[strata] making the routing profile $HOT on card $card (once; a minute or two) ..."
  # its own small context: the prompt is short, and a long CTX's cache would not fit next to the 203 slots on one card
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$card "$BIN" --model "$MODEL_DIR" --ctx 8704 $quant $split --gpus 1 --fixed-slots 203 --mtp 1 --mtp-depth 3 --freeze-cache \
    --route-trace "$DATA/routes.1" --chat "Implement and test a stable priority queue." --gen 256 >"$DATA/trace.log" 2>&1 ||
    { tail -3 "$DATA/trace.log" >&2; die "the profile trace failed; see $DATA/trace.log"; }
  "$PY" "$APP/nemochonk/nc_profile.py" "$DATA/routes.1" >"$HOT.tmp" && mv "$HOT.tmp" "$HOT"
fi

case "$GPUS" in
  1) args="$common $split --gpus 1 --expert-profile $HOT --fixed-slots 203 --mtp 1 --mtp-depth 3 --mtp-floor 0.65 --cache-warm 64 --cache-budget 16" ;;
  2) args="$common $split --gpus 2 --expert-profile $HOT --fixed-slots 442 --last-slots 456 --draft-slots 512 --mtp 1 --mtp-depth 3 --mtp-floor 0.50 --cache-warm 64 --cache-budget 4" ;;
  3) export CUDA_SCALE_LAUNCH_QUEUES=4x
     args="$common --gpus 3 --placement split --split-fast --chunk 1024 --tp-mx-q8 0 --graphs --split-pipe --cpu-threads 1 --mtp 1 --mtp-depth 3 --freeze-cache" ;;
  4) args="$common --gpus 4 --placement tp4 --graphs --chunk 2048 --tp-replicate-shared 1 --tp-local 1 --tp-stripes 16 --tp-rsag 1 --tp-wire fp32 --tp-pp-bf16 1 --tp-mx-q8 1 --tp-pack 1 --tp-parallel 1 --tp-wide 1 --tp-wide-verify 1 --cpu-threads 1 --mtp 1 --mtp-drafts 3 --freeze-cache" ;;
  *) die "GPUS must be 1, 2, 3 or 4 (got $GPUS)" ;;
esac
if [ -n "${CVEC:-}" ] && [ "$CVEC" != "off" ]; then
  [ -f "$CVEC" ] || die "CVEC=$CVEC is not a file"
  args="$args --cvec $CVEC --cvec-scale $CVEC_SCALE"
fi
args="$args ${EXTRA_ARGS:-}"

# the run config serve/server.py reads (serve/nemochonk_kind.py); serve makes the tokenizer from tekken.json
rm -rf /tmp/tokenizer         # made again from this image's tekken rule and template at every start (about 3 s), never an older copy
# shellcheck disable=SC2086
"$PY" - "$DATA/nemochonk.json" "$BIN" /tmp/tokenizer "$DATA/engine.log" "${MODEL_NAME:-mistral-5-nano}" $args <<'PY'
import json, sys
out, exe, tok, log, name, *args = sys.argv[1:]
json.dump({"arch": "nemochonk", "exe": exe, "tokenizer": tok, "log": log, "args": args, "model_name": name}, open(out, "w"), indent=1)
PY
echo "[strata] $GPUS card(s): strata-nemochonk $args"

set -- --engine strata --config "$DATA/nemochonk.json" --host 0.0.0.0 --port "$PORT"
if [ "${NO_API_KEY:-}" = 1 ]; then set -- "$@" --no-api-key
elif [ -n "${API_KEY:-}" ]; then set -- "$@" --api-key "$API_KEY"; fi
cd "$APP/terminal"
exec "$PY" -m serve.server "$@"
