#!/usr/bin/env bash
# Full local bootstrap: docker up, schema, sample data, sanity check.
#
# Usage:
#   ./scripts/bootstrap.sh        # full setup
#   ./scripts/bootstrap.sh --skip-deps    # if you've already installed Python deps
#
# Idempotent; safe to re-run.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

GREEN='\033[0;32m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${GREEN}[bootstrap]${NC} $*"; }
warn()  { echo -e "${YELLOW}[bootstrap]${NC} $*"; }
fatal() { echo -e "${RED}[bootstrap]${NC} $*" >&2; exit 1; }

SKIP_DEPS=0
for arg in "$@"; do
  case "$arg" in
    --skip-deps) SKIP_DEPS=1 ;;
    *) fatal "unknown arg: $arg" ;;
  esac
done

# -- 1. Pre-flight --------------------------------------------------------- #
info "checking prerequisites"
command -v docker >/dev/null 2>&1 || fatal "docker not found"
command -v python3 >/dev/null 2>&1 || fatal "python3 not found"
PY_VER=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
[[ "$PY_VER" > "3.10" ]] || fatal "python >= 3.11 required (found $PY_VER)"

# -- 2. .env --------------------------------------------------------------- #
if [ ! -f .env ]; then
  warn ".env missing; copying from .env.example"
  cp .env.example .env
  warn "edit .env to add your ANTHROPIC_API_KEY and GROQ_API_KEY before running investigations"
fi

# -- 3. Python deps -------------------------------------------------------- #
if [ "$SKIP_DEPS" -eq 0 ]; then
  if ! [ -d .venv ]; then
    info "creating virtualenv"
    python3 -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  info "installing Python deps (this may take a few minutes the first time)"
  pip install --upgrade pip --quiet
  pip install -e ".[dev]" --quiet
fi

# -- 4. Postgres + pgvector ----------------------------------------------- #
info "starting postgres (pgvector)"
docker compose -f docker/docker-compose.yml up -d postgres
info "waiting for postgres to be ready"
for i in $(seq 1 30); do
  if docker compose -f docker/docker-compose.yml exec -T postgres pg_isready -U sentinel >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# -- 5. Schema + sample data ----------------------------------------------- #
info "seeding database"
python3 scripts/seed_db.py

# -- 6. Sanity check ------------------------------------------------------- #
info "running retriever sanity check"
python3 -m sentinel.cli kb search "redis pool exhausted" --top-k 3 || \
  warn "retriever check failed; ensure deps installed and DB reachable"

cat <<EOF

${GREEN}-- bootstrap complete --${NC}

Next steps:
  1. Add your API keys to .env (ANTHROPIC_API_KEY, GROQ_API_KEY)
  2. Run an investigation on a sample bundle:
       sentinel investigate data/example_bundles/checkout_api_sev2.json
  3. Replay the golden set:
       sentinel eval replay
  4. Launch the demo UI:
       streamlit run src/sentinel/ui/streamlit_app.py

EOF
