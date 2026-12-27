#!/usr/bin/env bash
# ==============================================================================
# scripts/serve_cuckoo.sh — Harbor-HF-Jobs Launcher for Cuckoo Runtime (.sph)
# ==============================================================================
# Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
# No patent license is granted for commercial use.
# Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
# 2026138010, 2026138007, 2026138397.
#
# Drop-in server launcher following the `NielsRogge/harbor-hf-jobs` contract
# (`scripts/serve_llama.sh` / `scripts/serve_vllm.sh`):
#   1. Fetches a `.sph` model (+ `tokenizer.json`) from Hugging Face (or uses a
#      local `CUCKOO_LOCAL_MODEL` path) and pins revision + SHA-256.
#   2. Downloads and SHA-256-verifies the official prebuilt `cuckoo-runtime`
#      native archive (`libsph_shared`, zero PyTorch/cuDNN) unless `CUCKOO_LIB_PATH`
#      is already provided.
#   3. Starts `serve_cuckoo.py` under a crash-restarting supervisor, waits for
#      `GET /health`, prints the live `min_vram_gb` memory passport (`/v1/memory`)
#      including 4-bit spherical KV cache at `262,144` tokens, and runs
#      `scripts/run_benchmark.sh` with `MODEL_BASE_URL=http://127.0.0.1:$PORT/v1`.
#
# Environment variables:
#   CUCKOO_MODEL            HF repo ID, e.g. Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo
#   CUCKOO_SPH_FILE         Explicit .sph filename or pattern in repo (optional; auto-detects non-MTP .sph)
#   CUCKOO_LOCAL_MODEL      Use an already-local .sph path instead of downloading from HF
#   CUCKOO_TOKENIZER_FILE   Tokenizer filename in repo or local path (default: tokenizer.json)
#   CUCKOO_TOKENIZER_REPO   Fallback HF repo for tokenizer.json if absent in CUCKOO_MODEL
#   CUCKOO_REVISION         HF commit SHA/branch to pin (default: repo HEAD)
#   CUCKOO_RUNTIME_VERSION  cuckoo-runtime GitHub release tag (default: v0.2.3)
#   CUCKOO_RUNTIME_REPO     GitHub repo hosting prebuilt runtime tarballs (default: Nondual-Observer/cuckoo-runtime)
#   CUCKOO_RUNTIME_ASSET    Override release tarball filename (auto-detected by OS/arch/GPU)
#   CUCKOO_RUNTIME_SHA256   Optional explicit expected SHA-256 (overrides built-in / release SHA256SUMS)
#   CUCKOO_LIB_PATH         Optional pre-installed path to libsph_shared.{so,dylib}
#   CUCKOO_SERVER_PY        Optional path to serve_cuckoo.py (auto-located)
#   CUCKOO_CTX              Context capacity per slot (default: 262144)
#   CUCKOO_KV_CODEC         Live KV-cache codec: turbo (4-bit spherical, default) | q8 | fp16 | fp32
#   CUCKOO_BACKEND          Compute backend: auto | cuda | metal | cpu (default: auto)
#   CUCKOO_MTP              MTP speculative decoding: off (min VRAM @ 262K, default) | auto | on
#   CUCKOO_SPHOTA           Sphota v2 n-gram drafter: auto | on | off (default: auto)
#   CUCKOO_HOST_EMBED       Set to 1 to keep embed_tokens in host RAM for lowest discrete GPU VRAM
#   CUCKOO_LOOP_GUARD       Observer Loop Guard v2: active (default) | dry-run | off
#   CUCKOO_SAMPLING         Optional sampling CLI overrides (default: model .sph D-15 execution passport)
#   CUCKOO_ARGS             Extra CLI flags passed directly to serve_cuckoo.py
#   CUCKOO_ALIAS            Model ID advertised on /v1/models (default: derived from repo/file)
#   CUCKOO_MEMORY_ONLY      Set to 1 to print JSON memory passport at CUCKOO_CTX and exit 0
#   CUCKOO_SERVE_ONLY       Set to 1 to run server in foreground without invoking harbor benchmark
#   CUCKOO_BENCH            Set to 1 to run CUCKOO_BENCH_SCRIPT instead of run_benchmark.sh
#   CUCKOO_BENCH_SCRIPT     Default: scripts/probe_chat.py (or scripts/bench_openai.py)
#   CUCKOO_BENCH_ARGS       Extra flags for CUCKOO_BENCH_SCRIPT
#   CUCKOO_METRICS_INTERVAL Prometheus log interval in seconds (default: 300; 0 = off)
#   CUCKOO_MAX_RESTARTS     Supervisor restart budget after healthy start (default: 20)
#   SERVE_EXPOSED           Set to 1 in HF Jobs with in-sandbox agents (Pi 1.10.0)
# ==============================================================================
set -euo pipefail

if [[ -z "${CUCKOO_MODEL:-}" && -z "${CUCKOO_LOCAL_MODEL:-}" ]]; then
  echo "ERROR: Set CUCKOO_MODEL=<hf_org/repo> or CUCKOO_LOCAL_MODEL=/path/to/model.sph" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PORT="${CUCKOO_PORT:-8080}"
CTX="${CUCKOO_CTX:-262144}"
KV_CODEC="${CUCKOO_KV_CODEC:-turbo}"
BACKEND="${CUCKOO_BACKEND:-auto}"
MTP_MODE="${CUCKOO_MTP:-off}"
SPHOTA_MODE="${CUCKOO_SPHOTA:-auto}"
LOOP_GUARD="${CUCKOO_LOOP_GUARD:-active}"
MODEL_DIR="${MODEL_DIR:-/tmp/cuckoo-models}"
RUNTIME_DIR="${CUCKOO_RUNTIME_DIR:-/tmp/cuckoo-runtime}"
RUNTIME_VER="${CUCKOO_RUNTIME_VERSION:-v0.2.3}"
RUNTIME_REPO="${CUCKOO_RUNTIME_REPO:-Nondual-Observer/cuckoo-runtime}"

# SERVE_EXPOSED=1 (harbor-hf-jobs in-sandbox agents such as Pi 1.10.0):
# listen on all interfaces and export HF Jobs relay upstream.
HOST="${CUCKOO_HOST:-127.0.0.1}"
if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED=1 requires HF_JOB_ID (set in every HF job)}"
  HOST="0.0.0.0"
  export MODEL_RELAY_UPSTREAM="${HF_JOB_ID}--${PORT}.hf.jobs"
fi

# Hardware summary
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
elif [[ "$(uname -s)" == "Darwin" ]]; then
  echo "Apple Silicon host: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m) | RAM: $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GiB"
fi

sha256_file() {
  local f="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$f" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{print tolower($1)}'
  else
    python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$f"
  fi
}

# Known pinned SHA-256 digests for official `Nondual-Observer/cuckoo-runtime` release tarballs
pinned_runtime_sha256() {
  case "${RUNTIME_VER}:$1" in
    v0.2.3:cuckoo-engine-bin-macos-arm64-metal.tar.gz)
      echo "5cfd204e72467f1a56599830b8bb758d53396dd0e04da5797a17b9f1b1df5400" ;;
    v0.2.0:cuckoo-engine-bin-linux-x86_64-cuda.tar.gz)
      echo "eccbecb4ff6ff6548b0d71b520a37685b1f129a9adb75b4091cd9a2125bb72f1" ;;
    v0.2.0:cuckoo-engine-bin-linux-x86_64-cpu.tar.gz)
      echo "dc050ce16d0e6fd337d892189531891cdc4d9ccea11b1007874d6d9e2e8f2ad1" ;;
    v0.2.0:cuckoo-engine-bin-macos-arm64-metal.tar.gz)
      echo "1c1c7377cf56f50592127aeb9a134c388b0772a2a8d71a531320404109aa7a72" ;;
    v0.1.1:cuckoo-engine-bin-linux-x86_64-cuda.tar.gz)
      echo "60e749d98e40d4e92323285586f89a0823211655cdfc4cdbb1ab53be9bbc0fc1" ;;
    v0.1.1:cuckoo-engine-bin-linux-x86_64-cpu.tar.gz)
      echo "2000924d120a38738a20602e871e93fa3cb6c035db985e88f5169578b28c722f" ;;
    v0.1.1:cuckoo-engine-bin-macos-arm64-metal.tar.gz)
      echo "78a7e72b8d37ddac41078cfe3a314a00eec023cc141a7704e8ea644afe332558" ;;
    *)
      echo "" ;;
  esac
}

find_unpacked_lib() {
  find "$1" -type f \( -name 'libsph_shared.so' -o -name 'libsph_shared.dylib' \) 2>/dev/null | head -n 1 || true
}

find_unpacked_server_py() {
  if [[ -f "$1/python/serve_cuckoo.py" ]]; then
    echo "$1/python/serve_cuckoo.py"
  else
    find "$1" -type f -path '*/python/serve_cuckoo.py' 2>/dev/null | head -n 1 || true
  fi
}

# 1. Locate or download + SHA-256 verify `cuckoo-runtime` native shared library
LIB_PATH=""
extract_dir=""
_CUCKOO_UNPACK_TMP_DIR=""

cleanup_unpack_tmp() {
  if [[ -n "${_CUCKOO_UNPACK_TMP_DIR:-}" ]]; then
    rm -rf "$_CUCKOO_UNPACK_TMP_DIR"
    _CUCKOO_UNPACK_TMP_DIR=""
  fi
}

resolve_runtime_lib() {
  if [[ -n "${CUCKOO_LIB_PATH:-}" && -f "$CUCKOO_LIB_PATH" ]]; then
    LIB_PATH="$CUCKOO_LIB_PATH"
    return 0
  fi

  # Check local repo build tree first (development / prebuilt image)
  for cand in \
    "$REPO_ROOT/build/libsph_shared.dylib" \
    "$REPO_ROOT/build/libsph_shared.so" \
    "$REPO_ROOT/lib/libsph_shared.dylib" \
    "$REPO_ROOT/lib/libsph_shared.so" \
    "/opt/cuckoo-runtime/lib/libsph_shared.so" \
    "/opt/cuckoo-runtime/lib/libsph_shared.dylib"; do
    if [[ -f "$cand" ]]; then
      LIB_PATH="$cand"
      return 0
    fi
  done

  local os arch asset
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ -n "${CUCKOO_RUNTIME_ASSET:-}" ]]; then
    asset="$CUCKOO_RUNTIME_ASSET"
  elif [[ "$os" == "Darwin" && "$arch" == "arm64" ]]; then
    asset="cuckoo-engine-bin-macos-arm64-metal.tar.gz"
  elif [[ "$os" == "Linux" && "$arch" == "x86_64" ]]; then
    if [[ "$BACKEND" == "cpu" ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
      asset="cuckoo-engine-bin-linux-x86_64-cpu.tar.gz"
    else
      asset="cuckoo-engine-bin-linux-x86_64-cuda.tar.gz"
    fi
  else
    echo "ERROR: Unsupported host platform ($os/$arch); set CUCKOO_LIB_PATH or CUCKOO_RUNTIME_ASSET" >&2
    return 1
  fi

  mkdir -p "$RUNTIME_DIR"
  local asset_name="${asset##*/}"
  local url="https://github.com/${RUNTIME_REPO}/releases/download/${RUNTIME_VER}/${asset}"
  local sums_url="https://github.com/${RUNTIME_REPO}/releases/download/${RUNTIME_VER}/SHA256SUMS.txt"
  local tgz="${RUNTIME_DIR}/${asset_name}"

  local expected_sha="${CUCKOO_RUNTIME_SHA256:-$(pinned_runtime_sha256 "$asset_name")}"
  if [[ -z "$expected_sha" ]]; then
    echo "Fetching SHA256SUMS.txt for ${RUNTIME_REPO}@${RUNTIME_VER}..." >&2
    local sums_file="${RUNTIME_DIR}/SHA256SUMS-${RUNTIME_VER}.txt"
    local sums_part="${sums_file}.part.$$"
    if ! curl -fsSL "$sums_url" -o "$sums_part"; then
      rm -f "$sums_part"
      return 1
    fi
    mv -f "$sums_part" "$sums_file"
    expected_sha="$(awk -v a="$asset_name" '$2==a || $2==("./" a) {print tolower($1); exit}' "$sums_file")"
  fi
  if [[ -z "$expected_sha" ]]; then
    echo "ERROR: Could not resolve expected SHA-256 for ${asset_name}; refusing unverified download!" >&2
    return 1
  fi

  if [[ ! -f "$tgz" ]] || [[ "$(sha256_file "$tgz")" != "$expected_sha" ]]; then
    echo "Downloading ${url}..." >&2
    local tgz_part="${tgz}.part.$$"
    if ! curl -fsSL "$url" -o "$tgz_part"; then
      rm -f "$tgz_part"
      return 1
    fi
    mv -f "$tgz_part" "$tgz"
  fi

  local archive_sha256
  archive_sha256="$(sha256_file "$tgz")"
  if [[ "$archive_sha256" != "$expected_sha" ]]; then
    echo "ERROR: SHA-256 verification FAILED for ${asset_name}!" >&2
    echo "  expected: ${expected_sha}" >&2
    echo "  actual:   ${archive_sha256}" >&2
    rm -f "$tgz"
    return 1
  fi
  echo "Verified ${asset_name} SHA-256=${archive_sha256}" >&2

  # Key extraction cache directory by version, sanitized archive stem, and 12-hex SHA-256 prefix
  local sha12="${archive_sha256:0:12}"
  local archive_stem="${asset_name%.tar.gz}"
  archive_stem="${archive_stem%.tgz}"
  archive_stem="${archive_stem%.tar}"
  archive_stem="$(printf '%s' "$archive_stem" | LC_ALL=C sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[_.-]+//; s/[_.-]+$//')"
  [[ -n "$archive_stem" ]] || archive_stem="archive"
  extract_dir="${RUNTIME_DIR}/unpacked-${RUNTIME_VER}-${archive_stem}-${sha12}"

  local need_extract=0
  if [[ ! -d "$extract_dir" ]]; then
    need_extract=1
  elif [[ -z "$(find_unpacked_lib "$extract_dir")" || -z "$(find_unpacked_server_py "$extract_dir")" ]]; then
    echo "WARNING: Incomplete cached runtime directory ${extract_dir}; re-extracting..." >&2
    rm -rf "$extract_dir"
    need_extract=1
  fi

  if [[ "$need_extract" -eq 1 ]]; then
    local tmp_dir="${extract_dir}.tmp.$$"
    _CUCKOO_UNPACK_TMP_DIR="$tmp_dir"
    rm -rf "$tmp_dir"
    mkdir -p "$tmp_dir"
    trap cleanup_unpack_tmp INT TERM EXIT

    if ! tar -xzf "$tgz" -C "$tmp_dir"; then
      echo "ERROR: Failed to extract ${asset_name}" >&2
      cleanup_unpack_tmp
      trap - INT TERM EXIT
      return 1
    fi

    local tmp_lib tmp_srv
    tmp_lib="$(find_unpacked_lib "$tmp_dir")"
    tmp_srv="$(find_unpacked_server_py "$tmp_dir")"
    if [[ -z "$tmp_lib" || -z "$tmp_srv" ]]; then
      echo "ERROR: Required runtime files (libsph_shared.* and python/serve_cuckoo.py) not found inside ${asset_name}" >&2
      cleanup_unpack_tmp
      trap - INT TERM EXIT
      return 1
    fi

    # Atomic publish; handle concurrent launcher race cleanly without nesting tmp_dir inside extract_dir
    local published=0
    if [[ ! -e "$extract_dir" ]]; then
      if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import os,sys; os.rename(sys.argv[1], sys.argv[2])' "$tmp_dir" "$extract_dir" 2>/dev/null && published=1 || published=0
      elif [[ "$(uname -s)" == "Linux" ]]; then
        mv -T "$tmp_dir" "$extract_dir" 2>/dev/null && published=1 || published=0
      else
        mv "$tmp_dir" "$extract_dir" 2>/dev/null && published=1 || published=0
      fi
    fi

    if [[ "$published" -eq 1 ]]; then
      _CUCKOO_UNPACK_TMP_DIR=""
    else
      if [[ -d "$extract_dir" && -n "$(find_unpacked_lib "$extract_dir")" && -n "$(find_unpacked_server_py "$extract_dir")" ]]; then
        cleanup_unpack_tmp
      else
        echo "ERROR: Failed to publish extracted runtime to ${extract_dir}" >&2
        cleanup_unpack_tmp
        trap - INT TERM EXIT
        return 1
      fi
    fi
    trap - INT TERM EXIT
  fi

  local found_lib
  found_lib="$(find_unpacked_lib "$extract_dir")"
  if [[ -z "$found_lib" ]]; then
    echo "ERROR: libsph_shared not found inside ${asset_name}" >&2
    return 1
  fi
  LIB_PATH="$found_lib"
}

resolve_runtime_lib
LIB_DIR="$(dirname "$LIB_PATH")"
export CUCKOO_LIB_PATH="$LIB_PATH"
if [[ "$(uname -s)" == "Darwin" ]]; then
  export DYLD_LIBRARY_PATH="${LIB_DIR}${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
else
  export LD_LIBRARY_PATH="${LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
echo "Cuckoo shared library: $LIB_PATH"

# Locate `serve_cuckoo.py`
SERVER_PY="${CUCKOO_SERVER_PY:-}"
if [[ -z "$SERVER_PY" ]]; then
  for cand in \
    "$REPO_ROOT/python/serve_cuckoo.py" \
    "$SCRIPT_DIR/serve_cuckoo.py" \
    "${extract_dir:+${extract_dir}/python/serve_cuckoo.py}" \
    "$(cd "$LIB_DIR/.." 2>/dev/null && pwd)/python/serve_cuckoo.py"; do
    if [[ -n "$cand" && -f "$cand" ]]; then
      SERVER_PY="$cand"
      break
    fi
  done
  if [[ -z "$SERVER_PY" && -n "$extract_dir" && -d "$extract_dir" ]]; then
    SERVER_PY="$(find_unpacked_server_py "$extract_dir")"
  fi
fi
if [[ -z "$SERVER_PY" || ! -f "$SERVER_PY" ]]; then
  echo "ERROR: Could not locate serve_cuckoo.py (set CUCKOO_SERVER_PY)" >&2
  exit 1
fi

# 2. Download or resolve `.sph` model + `tokenizer.json`
t0="$(date +%s)"
MODEL_FILE=""
TOKENIZER_FILE=""
RESOLVED_REV="${CUCKOO_REVISION:-}"

if [[ -n "${CUCKOO_LOCAL_MODEL:-}" ]]; then
  MODEL_FILE="$CUCKOO_LOCAL_MODEL"
  [[ -f "$MODEL_FILE" ]] || { echo "ERROR: CUCKOO_LOCAL_MODEL not found: $MODEL_FILE" >&2; exit 1; }
  if [[ -n "${CUCKOO_TOKENIZER_FILE:-}" && -f "$CUCKOO_TOKENIZER_FILE" ]]; then
    TOKENIZER_FILE="$CUCKOO_TOKENIZER_FILE"
  elif [[ -f "$(dirname "$MODEL_FILE")/tokenizer.json" ]]; then
    TOKENIZER_FILE="$(dirname "$MODEL_FILE")/tokenizer.json"
  fi
else
  mkdir -p "$MODEL_DIR"
  echo "Resolving and downloading .sph model from ${CUCKOO_MODEL} (${CUCKOO_SPH_FILE:-auto})..."
  DL_INFO=()
  while IFS= read -r line; do
    DL_INFO+=("$line")
  done < <(python3 - "$CUCKOO_MODEL" "${CUCKOO_SPH_FILE:-}" "${CUCKOO_TOKENIZER_FILE:-tokenizer.json}" "${CUCKOO_TOKENIZER_REPO:-}" "${CUCKOO_REVISION:-}" "$MODEL_DIR" <<'PY'
import hashlib, json, os, sys, urllib.request
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.utils import build_hf_headers

repo, sph_pat, tok_file, tok_repo, rev, local_dir = sys.argv[1:7]
api = HfApi()
info = api.model_info(repo, revision=rev or None, files_metadata=True)
commit_sha = info.sha or rev or "main"
sibs = [s.rfilename for s in (info.siblings or [])]

# Select .sph weight file (when auto-selecting, prefer C11 LLM containers SPH4F64/SPHUNIF/SPH4CPU)
sph_cands = [f for f in sibs if f.endswith(".sph") and "mtp" not in Path(f).name.lower()]
if sph_pat:
    exact = [f for f in sibs if f == sph_pat or Path(f).name == sph_pat]
    matched = exact if exact else [f for f in sph_cands if sph_pat in f]
else:
    compatible = []
    headers = {**build_hf_headers(), "Range": "bytes=0-7"}
    for cand in sorted(sph_cands):
        try:
            url = hf_hub_url(repo_id=repo, filename=cand, revision=commit_sha)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as r:
                magic = r.read(8)
            if magic.startswith((b"SPH4F64", b"SPHUNIF", b"SPH4CPU")):
                compatible.append(cand)
        except Exception:
            pass
    matched = compatible if compatible else sorted(sph_cands)
if not matched:
    raise SystemExit(f"No .sph file matching {sph_pat!r} in {repo} (found: {sibs})")
chosen_sph = matched[0]

sph_path = hf_hub_download(repo_id=repo, filename=chosen_sph, revision=commit_sha, local_dir=local_dir)
tok_path = ""
if tok_file in sibs:
    tok_path = hf_hub_download(repo_id=repo, filename=tok_file, revision=commit_sha, local_dir=local_dir)
elif tok_repo:
    tok_path = hf_hub_download(repo_id=tok_repo, filename="tokenizer.json", local_dir=local_dir)

# Record model_revision.json matching harbor-hf-jobs provenance schema
h = hashlib.sha256()
with open(sph_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
rev_meta = {
    "repo": repo,
    "revision": commit_sha,
    "files": [{"path": chosen_sph, "size": os.path.getsize(sph_path), "sha256": h.hexdigest()}],
}
Path("/tmp/model_revision.json").write_text(json.dumps(rev_meta, indent=2), encoding="utf-8")

print(sph_path)
print(tok_path)
print(commit_sha)
PY
  )
  MODEL_FILE="${DL_INFO[0]:-}"
  TOKENIZER_FILE="${DL_INFO[1]:-}"
  RESOLVED_REV="${DL_INFO[2]:-}"
  export MODEL_REVISION_FILE=/tmp/model_revision.json
fi

[[ -f "$MODEL_FILE" ]] || { echo "ERROR: Failed to resolve MODEL_FILE" >&2; exit 1; }
echo "Model file: $MODEL_FILE ($(du -h "$MODEL_FILE" | cut -f1), $(( $(date +%s) - t0 ))s, rev=${RESOLVED_REV:-local})"

ALIAS="${CUCKOO_ALIAS:-${CUCKOO_MODEL:-$(basename "$MODEL_FILE" .sph)}}"
if [[ -n "${CUCKOO_MODEL:-}" && -n "${CUCKOO_SPH_FILE:-}" && -z "${CUCKOO_ALIAS:-}" ]]; then
  ALIAS="${CUCKOO_MODEL}-$(basename "$MODEL_FILE" .sph)"
fi

SERVER_ARGS=(
  --model "$MODEL_FILE"
  --lib "$LIB_PATH"
  --host "$HOST"
  --port "$PORT"
  --alias "$ALIAS"
  --backend "$BACKEND"
  --max-seq "$CTX"
  --kv-codec "$KV_CODEC"
  --mtp "$MTP_MODE"
  --sphota "$SPHOTA_MODE"
  --loop-guard "$LOOP_GUARD"
)
if [[ -n "$TOKENIZER_FILE" ]]; then
  SERVER_ARGS+=(--tokenizer "$TOKENIZER_FILE")
fi
if [[ "${CUCKOO_HOST_EMBED:-0}" == 1 ]]; then
  SERVER_ARGS+=(--host-embed)
fi

# 3. Optional memory-passport-only mode (for leaderboard VRAM Pareto verification)
if [[ "${CUCKOO_MEMORY_ONLY:-0}" == 1 ]]; then
  # shellcheck disable=SC2086
  exec python3 "$SERVER_PY" "${SERVER_ARGS[@]}" ${CUCKOO_SAMPLING:-} ${CUCKOO_ARGS:-} --print-memory-passport
fi

# 4. Supervise `serve_cuckoo.py` (exact harbor-hf-jobs restart contract)
LOG="${CUCKOO_LOG:-/tmp/cuckoo-server.log}"
CHILD_PID_FILE="/tmp/cuckoo-server.pid"
HEALTHY_MARKER="/tmp/cuckoo-server.healthy"

supervise_server() {
  local restarts=0 rc
  while :; do
    # shellcheck disable=SC2086
    python3 "$SERVER_PY" "${SERVER_ARGS[@]}" ${CUCKOO_SAMPLING:-} ${CUCKOO_ARGS:-} >>"$LOG" 2>&1 &
    echo $! >"$CHILD_PID_FILE"
    wait $! && rc=0 || rc=$?
    [[ -f "$HEALTHY_MARKER" ]] || return "$rc"
    restarts=$((restarts + 1))
    echo "CUCKOO_SERVER_RESTART n=$restarts exit=$rc at $(date -u +%FT%TZ)"
    echo "CUCKOO_SERVER_RESTART n=$restarts exit=$rc" >>"$LOG"
    [[ "$restarts" -le "${CUCKOO_MAX_RESTARTS:-20}" ]] || { echo "cuckoo-server: too many restarts"; return "$rc"; }
    sleep 5
  done
}

rm -f "$HEALTHY_MARKER"
: >"$LOG"
supervise_server &
SERVER_PID=$!

cleanup() {
  local cpid=""
  [[ -f "$CHILD_PID_FILE" ]] && cpid="$(cat "$CHILD_PID_FILE" 2>/dev/null || true)"
  if [[ -n "$cpid" ]]; then
    kill -TERM "$cpid" 2>/dev/null || true
  fi
  kill -TERM "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for cuckoo-server (pid $SERVER_PID, ctx=$CTX, kv_codec=$KV_CODEC, mtp=$MTP_MODE)..."
for _ in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: cuckoo-server exited before becoming healthy:" >&2
    tail -50 "$LOG" >&2
    exit 1
  fi
  sleep 2
done
curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null || {
  echo "ERROR: cuckoo-server not healthy after timeout:" >&2
  tail -50 "$LOG" >&2
  exit 1
}
touch "$HEALTHY_MARKER"

# Print startup banner & exact live memory passport (`min_vram_gb` at 262,144 tokens)
head -20 "$LOG" || true
echo "=== Cuckoo Live Memory Passport (GET /v1/memory) ==="
curl -sf "http://127.0.0.1:${PORT}/v1/memory" | python3 -m json.tool || true

# Optional serve-only foreground mode for local / manual sessions
if [[ "${CUCKOO_SERVE_ONLY:-0}" == 1 ]]; then
  echo "MODEL_BASE_URL=http://${HOST}:${PORT}/v1 MODEL_ID=${ALIAS} PROVIDER=cuckoo"
  wait "$SERVER_PID"
  exit $?
fi

# Periodic Prometheus metrics logger (mirrors `serve_llama.sh` `metrics_loop`)
metrics_loop() {
  local interval="${CUCKOO_METRICS_INTERVAL:-300}" prev="" cur
  [[ "$interval" -gt 0 ]] || return 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    cur="$(date +%s) $(curl -sf "http://127.0.0.1:${PORT}/metrics" | awk '
      /^cuckoo:tokens_predicted_total /{p=$2} /^cuckoo:prompt_tokens_total /{q=$2}
      /^cuckoo:requests_processing /{r=$2} /^cuckoo:tokens_predicted_seconds_total /{g=$2}
      END{printf "%s %s %s %s", p+0, q+0, r+0, g+0}')"
    if [[ -n "$prev" ]]; then
      awk -v a="$prev" -v b="$cur" 'BEGIN{split(a,x," "); split(b,y," "); dt=y[1]-x[1]; if (dt<=0) exit;
        gen=(y[2]-x[2])/dt; pp=(y[3]-x[3])/dt; gs=y[5]-x[5];
        printf "CUCKOO_METRICS gen_tok_s=%.1f prompt_tok_s=%.1f in_flight=%d gen_tok_s_per_request=%s\n",
          gen, pp, y[4], (gs>0 ? sprintf("%.1f", (y[2]-x[2])/gs) : "-")}'
    fi
    prev="$cur"
    sleep "$interval"
  done
}
metrics_loop &
METRICS_PID=$!

# 5. Export harbor-hf-jobs contract vars and execute benchmark / probe
export MODEL_BASE_URL="http://127.0.0.1:${PORT}/v1"
export MODEL_ID="$ALIAS"
export PROVIDER="cuckoo"

status=0
if [[ "${CUCKOO_BENCH:-0}" == 1 ]]; then
  # shellcheck disable=SC2086
  python3 "$REPO_ROOT/${CUCKOO_BENCH_SCRIPT:-scripts/probe_chat.py}" --url "http://127.0.0.1:${PORT}" ${CUCKOO_BENCH_ARGS:-} || status=$?
else
  bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
fi

kill "$METRICS_PID" 2>/dev/null || true
echo "--- cuckoo-server log (tail) ---"
grep -c "CUCKOO_SERVER_RESTART" "$LOG" | sed 's/^/cuckoo-server restarts: /' || true
grep -iE "error|fail|out of memory" "$LOG" | tail -20 || true
tail -10 "$LOG" || true
exit "$status"
