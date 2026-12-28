# Python 3.12
Install Python 3.12 first (including the Windows Python launcher). From the extracted Project28 directory:

Windows CMD: double-click setup_windows.bat or run it in CMD. Then:
```
.venv\Scripts\activate.bat
python -m src.train
python -m src.evaluate
python -m app.main
```
PowerShell: use `.\.venv\Scripts\python.exe -m src.train` (and similarly for evaluate and app.main) if activation is blocked.

Linux/macOS with python3.12 available:
```
bash setup_linux.sh
source .venv/bin/activate
python -m src.train
python -m src.evaluate
python -m app.main
```
Open http://127.0.0.1:5000. Run evaluation only after choosing the model on validation. Internet is needed to install dependencies. Do not commit .venv. To verify: `python --version` and `python -m unittest discover -s tests` (after training).
