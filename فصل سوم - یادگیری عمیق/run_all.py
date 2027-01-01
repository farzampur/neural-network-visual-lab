"""Run all chapter 3 lessons in one process (shared deterministic model cache)."""
from labkit import run

def main():
    for number in range(1, 13):
        print(f"Running lesson {number:02d}/12", flush=True)
        run(number)
    print("All 12 chapter 3 experiments completed.")

if __name__ == "__main__":
    main()
