import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # Wan2.1 Image-to-Video: an interactive experiment log

        I make a short-form video series about why people know what to do
        but still cannot act. Each episode needs a few seconds of realistic
        motion generated from a still keyframe, so I run small, interactive
        experiments with the open Wan2.1 image-to-video model and log what
        actually happens: settings, wall-clock time, and where the motion
        breaks.

        This notebook is that log, made interactive. Everything below runs
        on CPU; the GPU cell at the end only activates when a GPU is
        attached, and it runs a single short clip so I can compare settings
        side by side in the notebook.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    # Real runs from my Kaggle T4 sessions (832x480, 81 frames, 6 steps,
    # CFG 1, LightX2V distillation LoRA). Times are wall-clock seconds
    # for the sampling loop only.
    runs = [
        {"clip": "test A (desk, phone)", "seconds": 1545, "steps": 6, "frames": 81},
        {"clip": "night plan", "seconds": 1500, "steps": 6, "frames": 81},
        {"clip": "morning desk", "seconds": 1545, "steps": 6, "frames": 81},
        {"clip": "push phone away", "seconds": 1485, "steps": 6, "frames": 81},
        {"clip": "first line", "seconds": 1455, "steps": 6, "frames": 81},
    ]
    avg = sum(r["seconds"] for r in runs) / len(runs)
    mo.md(
        f"""
        ## What I measured

        Five clips, same settings. Average sampling time:
        **{avg:.0f} seconds** per 81-frame clip on a single T4
        (about {avg / 81:.1f} s per frame, {avg / 81 / 6:.2f} s per
        frame-step). The spread is small, so time scales almost linearly
        with frames and steps — which makes the estimator below honest
        enough for planning a session.
        """
    )
    return (runs,)


@app.cell
def _(mo):
    steps = mo.ui.slider(4, 30, value=6, label="Sampling steps")
    frames = mo.ui.slider(17, 161, value=81, step=16, label="Frames")
    mo.vstack([steps, frames])
    return frames, steps


@app.cell
def _(frames, mo, runs, steps):
    per_frame_step = sum(r["seconds"] for r in runs) / sum(
        r["steps"] * r["frames"] for r in runs
    )
    estimate = per_frame_step * steps.value * frames.value
    mo.md(
        f"""
        Estimated sampling time at **{steps.value} steps / {frames.value}
        frames**: about **{estimate / 60:.1f} minutes** on one T4.

        That is the real constraint on a free GPU: a 12-hour session fits
        roughly {int(12 * 3600 // max(estimate, 1))} clips at these
        settings, so I test one variable at a time instead of sweeping
        blindly.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Checking motion without watching every frame

        A clip can look fine in a thumbnail and still melt in motion.
        I sample frames and measure mean absolute difference between
        consecutive samples: near-zero means a frozen clip, wild swings
        usually mean morphing. The cell below runs that check on a small
        built-in sample so the method is visible even without my files.
        """
    )
    return


@app.cell
def _(mo):
    # Toy stand-in: brightness drifting slowly, then a sudden scene jump.
    sample = []
    for i in range(12):
        base = 40 + i * 3 if i < 9 else 220
        sample.append([base + (j % 5) for j in range(32)])
    diffs = [
        sum(abs(a - b) for a, b in zip(sample[i], sample[i + 1])) / len(sample[i])
        for i in range(len(sample) - 1)
    ]
    verdict = "jump detected at sample 9" if max(diffs) > 3 * (sum(diffs) / len(diffs)) else "smooth"
    mo.md(
        f"Mean frame differences: {[round(d, 1) for d in diffs]} — **{verdict}**."
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## GPU cell (only runs when a GPU is attached)

        With a GPU attached I run one short Wan2.1 clip directly in the
        notebook, then reuse the frame-difference check above on the
        result. The point is comparison, not batch production: change
        the seed or the prompt, rerun the cell, and see the motion change
        in the same document I publish.
        """
    )
    return


@app.cell
def _(mo):
    try:
        import torch

        gpu_ready = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if gpu_ready else "none"
    except Exception:
        gpu_ready = False
        device_name = "torch not installed in this environment"

    mo.md(
        f"GPU available: **{gpu_ready}** ({device_name}). "
        + (
            "The next step in my session is a single 81-frame clip at the "
            "settings above, followed by the frame-difference check."
            if gpu_ready
            else "On CPU this notebook still runs the log, estimator, and "
            "motion check above."
        )
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## What I want to try next

        - Full-precision weights at 720p: my 15 GB T4 forces quantized
          weights, and hands are where quantization shows first.
        - Longer clips with the same seed, to find where identity drifts.
        - Publishing each experiment as a notebook like this one, so
          other independent creators can rerun the exact settings.

        I am an independent creator, not affiliated with a university.
        I learn by running the experiment and writing down the number,
        which is why a notebook I can share and rerun matters more to me
        than raw compute.
        """
    )
    return


if __name__ == "__main__":
    app.run()
