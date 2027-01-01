from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from .data import make_dataset
from .network import MLP

def _save_animation(anim, path, fps=8):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    try:
        anim.save(path, writer=FFMpegWriter(fps=fps, bitrate=1400))
    except (RuntimeError, FileNotFoundError):
        # GIF fallback remains useful on machines without ffmpeg.
        anim.save(path.with_suffix(".gif"), writer=PillowWriter(fps=fps))

def training_video(out, epochs=30, seed=7):
    X, y = make_dataset(420, seed=seed)
    model = MLP(seed=seed)
    hist = model.train(X, y, epochs=epochs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    def frame(i):
        axes[0].clear(); axes[1].clear()
        axes[0].plot(hist["loss"][:i+1], label="Binary cross-entropy")
        axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss"); axes[0].grid(alpha=.25)
        axes[1].plot(hist["accuracy"][:i+1], label="Accuracy")
        axes[1].set(title="Training accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0,1.05)); axes[1].grid(alpha=.25)
        fig.suptitle(f"Neural network learning | epoch {i+1}/{epochs}")
    anim = FuncAnimation(fig, frame, frames=epochs, interval=180, repeat=False)
    _save_animation(anim, out); plt.close(fig)
    return hist

def testing_video(out, seed=23):
    X, y = make_dataset(80, seed=seed)
    train_x, train_y = make_dataset(700, seed=seed+1)
    model = MLP(seed=seed); model.train(train_x, train_y, epochs=35)
    probs = model.predict_proba(X); preds = (probs>=.5).astype(int)
    fig, ax = plt.subplots(figsize=(8, 5))
    def frame(i):
        ax.clear()
        ax.bar(range(i+1), probs[:i+1], color=["#2a9d8f" if p==t else "#e76f51" for p,t in zip(preds[:i+1],y[:i+1])])
        ax.axhline(.5, color="black", linestyle="--", linewidth=1)
        ax.set(ylim=(0,1), xlabel="Test sample", ylabel="P(circle)", title=f"Testing predictions | {i+1}/{len(X)}")
        ax.text(.02,.95,f"Running accuracy: {np.mean(preds[:i+1]==y[:i+1]):.1%}",transform=ax.transAxes,va="top")
        ax.grid(axis="y",alpha=.2)
    anim=FuncAnimation(fig,frame,frames=len(X),interval=90,repeat=False)
    _save_animation(anim,out,fps=10); plt.close(fig)
    return float(np.mean(preds==y))

def make_all(output_dir="outputs/videos"):
    p=Path(output_dir); p.mkdir(parents=True,exist_ok=True)
    training_video(p/"training.mp4")
    acc=testing_video(p/"testing.mp4")
    return acc
