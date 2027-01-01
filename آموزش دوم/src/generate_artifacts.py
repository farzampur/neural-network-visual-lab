from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from .train_model import train_and_save

OUT = Path("outputs")
def main():
    model, history, accuracy = train_and_save()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(history["loss"])+1), history["loss"], marker=".")
    ax.set(title="Training loss", xlabel="Epoch", ylabel="Binary cross-entropy"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT/"figures"/"training-loss.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(history["accuracy"])+1), history["accuracy"], marker=".")
    ax.set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0,1.05)); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT/"figures"/"training-accuracy.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5)); ax.axis("off")
    layers = [(0.08, 10, "Input\n256 pixels"), (0.50, 12, "Hidden\n32 neurons"), (0.92, 1, "Output\nSquare/Circle")]
    for x, count, title in layers:
        ys = np.linspace(.12, .88, count)
        for y in ys: ax.scatter(x, y, s=100, zorder=3)
        ax.text(x, .03, title, ha="center", va="top")
    for y1 in np.linspace(.12,.88,10):
        for y2 in np.linspace(.12,.88,12): ax.plot([.08,.50],[y1,y2], alpha=.08, lw=.5)
    for y in np.linspace(.12,.88,12): ax.plot([.50,.92],[y,.5], alpha=.25, lw=.8)
    ax.set_title("Fully connected neural network architecture")
    fig.tight_layout(); fig.savefig(OUT/"figures"/"network-architecture.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    def frame(i):
        axes[0].clear(); axes[1].clear()
        axes[0].plot(history["loss"][:i+1]); axes[0].set(title="Training loss", xlabel="Epoch")
        axes[1].plot(history["accuracy"][:i+1]); axes[1].set(title="Training accuracy", xlabel="Epoch", ylim=(0,1.05))
        fig.suptitle(f"Training progress | epoch {i+1}/{len(history['loss'])}")
    anim = FuncAnimation(fig, frame, frames=len(history["loss"]), interval=160)
    try: anim.save(OUT/"videos"/"training-progress.mp4", writer=FFMpegWriter(fps=8))
    except (RuntimeError, FileNotFoundError): anim.save(OUT/"videos"/"training-progress.gif", writer=PillowWriter(fps=8))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,4))
    def arch(i):
        ax.clear(); ax.axis("off")
        ax.text(.5,.92,"Camera photo → grayscale → threshold → contours → crop → MLP → labels",
                ha="center", va="center", wrap=True, fontsize=11)
        positions=[(.08,.5),(.28,.5),(.48,.5),(.68,.5),(.88,.5)]
        labels=["Phone image","Preprocess","Find objects","Classify crop","Square / Circle"]
        for j,((x,y),label) in enumerate(zip(positions,labels)):
            ax.text(x,y,label,ha="center",va="center",bbox=dict(boxstyle="round",fc="white",ec="black"))
            if j<4: ax.annotate("",xy=(positions[j+1][0]-.07,y),xytext=(x+.07,y),arrowprops=dict(arrowstyle="->"))
        ax.set_title(f"Object detection pipeline | stage {min(i+1,5)}/5")
    anim2=FuncAnimation(fig,arch,frames=5,interval=700)
    try: anim2.save(OUT/"videos"/"detection-pipeline.mp4",writer=FFMpegWriter(fps=2))
    except (RuntimeError,FileNotFoundError): anim2.save(OUT/"videos"/"detection-pipeline.gif",writer=PillowWriter(fps=2))
    plt.close(fig)
    print(f"Test accuracy: {accuracy:.3%}")
if __name__ == "__main__": main()
