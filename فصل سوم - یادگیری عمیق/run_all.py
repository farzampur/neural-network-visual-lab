from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
for n in range(1,13):
    print(f"Running lesson {n:02d}",flush=True)
    subprocess.run([sys.executable,str(root/"labkit.py"),str(n)],cwd=root,check=True)
print("All 12 experiments completed.")
