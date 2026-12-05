# `env/` — environment

| File | Contents |
|---|---|
| `requirements.lock` | exact package versions used in all runs (PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.4.6, Optuna 4.9.0, …) |
| `env.ps1`, `env.sh` | environment variables for Windows PowerShell and bash |
| `KURULUM.md` | setup notes (Turkish) |

```bash
uv venv env/.venv -p 3.11
uv pip install -r env/requirements.lock --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```
