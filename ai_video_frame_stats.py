import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
        # AI video frame-statistics demo

        This small marimo notebook was prepared as an example for a molab
        additional-compute request. It simulates per-frame brightness
        statistics for an AI video pipeline and summarizes them reactively.
        """
    )
    return


@app.cell
def _(mo):
    frames = mo.ui.slider(start=10, stop=240, step=10, value=60, label="Frames to simulate")
    frames
    return (frames,)


@app.cell
def _(frames, mo):
    import math
    import statistics

    brightness = [
        0.5 + 0.3 * math.sin(2 * math.pi * i / 24) + 0.05 * math.sin(i / 3)
        for i in range(frames.value)
    ]
    summary = {
        "frames": len(brightness),
        "mean_brightness": round(statistics.fmean(brightness), 4),
        "min_brightness": round(min(brightness), 4),
        "max_brightness": round(max(brightness), 4),
    }
    print(summary)
    mo.md(f"**Summary:** `{summary}`")
    return (brightness, summary)


@app.cell
def _(brightness, mo):
    preview = [round(v, 3) for v in brightness[:12]]
    mo.md(f"First frames (brightness): `{preview}`")
    return


if __name__ == "__main__":
    app.run()
