# Project & BigQuery Environment Check (single composite command)
python3 -c "import sys, shutil; print('Python:', sys.version.split()[0]); print('uv:', shutil.which('uv')); print('venv_mod:', __import__('importlib.util').find_spec('venv') is not None)"
