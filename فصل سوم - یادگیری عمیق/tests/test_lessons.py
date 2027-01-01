from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def test_all_lessons_generate_figures():
    subprocess.run([sys.executable,str(ROOT/"run_all.py")],cwd=ROOT,check=True)
    for n in range(1,13):
        assert (ROOT/"outputs"/"figures"/f"lesson-{n:02d}.png").is_file()
