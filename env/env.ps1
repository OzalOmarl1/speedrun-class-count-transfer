# 2.6 ortam değişkenleri — her PowerShell komutundan önce: . E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f\env\env.ps1
# Kural: bütün önbellek/geçici dosyalar E: altında (C: korunur). exFAT → link yok (UV_LINK_MODE=copy).
$env:UV_CACHE_DIR = 'E:\yzmakaleuretimskill\.cache\uv'
$env:UV_PYTHON_INSTALL_DIR = 'E:\yzmakaleuretimskill\.cache\uv-python'
$env:UV_LINK_MODE = 'copy'
$env:PIP_CACHE_DIR = 'E:\yzmakaleuretimskill\.cache\pip'
$env:HF_HOME = 'E:\yzmakaleuretimskill\.cache\hf'
$env:TORCH_HOME = 'E:\yzmakaleuretimskill\.cache\torch'
$env:XDG_CACHE_HOME = 'E:\yzmakaleuretimskill\.cache\xdg'
$env:TEMP = 'E:\yzmakaleuretimskill\.tmp'
$env:TMP = 'E:\yzmakaleuretimskill\.tmp'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:WS = 'E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f'
$env:PY = "$env:WS\env\.venv\Scripts\python.exe"
# torch.compile/triton onbellekleri E:'de (orkestrasyon KARAR compile; C:'ye ~/.triton ve Temp yazilmaz) - 2026-10-14
$env:TORCHINDUCTOR_CACHE_DIR = 'E:\yzmakaleuretimskill\.cache\inductor'
$env:TRITON_CACHE_DIR = 'E:\yzmakaleuretimskill\.cache\triton'
$env:TRITON_HOME = 'E:\yzmakaleuretimskill\.cache\triton_home'

# 2026-10-20 sef: kuyruk.py cp1254 UnicodeDecodeError -> UTF-8 kipi
$env:PYTHONUTF8 = "1"
