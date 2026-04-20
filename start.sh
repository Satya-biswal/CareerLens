#!/usr/bin/env bash
set -e

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║     CareerLens AI · Startup Script       ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ── Check Python ──────────────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "❌  Python 3 is not installed. Please install Python 3.9+ first."
  exit 1
fi

PYTHON_VER=$(python3 -c "import sys; print(sys.version_info.major*10+sys.version_info.minor)")
if [ "$PYTHON_VER" -lt 39 ]; then
  echo "❌  Python 3.9+ required. Found: $(python3 --version)"
  exit 1
fi

# ── Virtual Environment ───────────────────────────────────────────────────────
VENV_DIR="backend/venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "📦  Creating virtual environment..."
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

echo "📥  Installing / verifying dependencies..."
pip install -q --upgrade pip
pip install -q -r backend/requirements.txt

echo ""
echo "✅  Dependencies ready."
echo ""

# ── Gemini Key ────────────────────────────────────────────────────────────────
if [ -n "$GEMINI_API_KEY" ]; then
  echo "🔑  Gemini key found in environment."
else
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "  🔑  OPTIONAL: Enter your Gemini API key"
  echo "  (Press Enter to skip – you can set it in the UI)"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  read -r -p "  Gemini API Key: " USER_KEY
  if [ -n "$USER_KEY" ]; then
    export GEMINI_API_KEY="$USER_KEY"
    echo "  ✅  Key set for this session."
  else
    echo "  ℹ️   No key provided. Set it later in the UI."
  fi
fi

echo ""
echo "🚀  Starting Flask backend on http://localhost:5000 ..."
echo "    (First run trains models – may take ~30 seconds)"
echo ""

# ── Start Backend ─────────────────────────────────────────────────────────────
cd backend
python3 app.py &
BACKEND_PID=$!
cd ..

# Wait for backend
echo "⏳  Waiting for backend to be ready..."
for i in $(seq 1 60); do
  if curl -s http://localhost:5000/api/health > /dev/null 2>&1; then
    echo "✅  Backend is ready!"
    break
  fi
  sleep 2
done

echo ""
echo "🌐  Opening frontend..."
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Frontend: file://$(pwd)/frontend/index.html"
echo "  Backend:  http://localhost:5000"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Open in browser
if command -v xdg-open &>/dev/null; then
  xdg-open "$(pwd)/frontend/index.html"
elif command -v open &>/dev/null; then
  open "$(pwd)/frontend/index.html"
fi

echo "Press Ctrl+C to stop the server."
wait $BACKEND_PID
