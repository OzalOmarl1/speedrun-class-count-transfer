# 2.6 ortam değişkenleri (Git Bash) — source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh
export UV_CACHE_DIR='E:\yzmakaleuretimskill\.cache\uv'
export UV_PYTHON_INSTALL_DIR='E:\yzmakaleuretimskill\.cache\uv-python'
export UV_LINK_MODE=copy
export PIP_CACHE_DIR='E:\yzmakaleuretimskill\.cache\pip'
export HF_HOME='E:\yzmakaleuretimskill\.cache\hf'
export TORCH_HOME='E:\yzmakaleuretimskill\.cache\torch'
export XDG_CACHE_HOME='E:\yzmakaleuretimskill\.cache\xdg'
export TEMP='E:\yzmakaleuretimskill\.tmp' TMP='E:\yzmakaleuretimskill\.tmp'
export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
export WS=/e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f
export SK=/e/yzmakaleuretimskill/.claude/skills/konudan-makale/scripts
export PY="$WS/env/.venv/Scripts/python.exe"
export PY0='E:\yzmakaleuretimskill\.cache\uv-python\cpython-3.11.17-windows-x86_64-none\python.exe'
# torch.compile/triton önbellekleri E:'de (orkestrasyon KARAR compile; C:'ye ~/.triton ve Temp yazılmaz) — 2026-10-14
export TORCHINDUCTOR_CACHE_DIR='E:\yzmakaleuretimskill\.cache\inductor' TRITON_CACHE_DIR='E:\yzmakaleuretimskill\.cache\triton'
export TRITON_HOME='E:\yzmakaleuretimskill\.cache\triton_home'

# 2026-10-20 şef: kuyruk.py alt süreç çıktısını cp1254 ile çözüp UnicodeDecodeError veriyordu → UTF-8 kipi (deney-yurutucu teşhisi)
export PYTHONUTF8=1
