"""Live training progress: progress bar + live loss / dev-F1 chart.

Works in two places:
* Jupyter notebook - a tqdm widget and a chart redrawn inside the cell.
* Terminal script  - a tqdm bar in the console and a separate chart window.
Every update is also appended to a JSON-lines log file.
"""
import json
import os
import sys
import time

import matplotlib


def _in_notebook() -> bool:
    return "ipykernel" in sys.modules


class LiveProgress:
    def __init__(self, title: str, total_steps: int, log_path: str = None,
                 show_window: bool = True):
        if not _in_notebook() and show_window:
            try:
                matplotlib.use("TkAgg")
            except Exception:
                pass
            # Redraws must not pull the chart window in front of other windows.
            matplotlib.rcParams["figure.raise_window"] = False
        import matplotlib.pyplot as plt
        from tqdm.auto import tqdm

        self.plt = plt
        self.title = title
        self.notebook = _in_notebook()
        self.show = show_window
        self.bar = tqdm(total=total_steps, desc=title, unit="step", dynamic_ncols=True)
        self.steps, self.losses = [], []
        self.eval_steps, self.eval_f1, self.eval_acc = [], [], []
        self.log_path = log_path
        self.t0 = time.time()
        self._handle = None
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        if self.show:
            if not self.notebook:
                plt.ion()
            self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(11, 4))
            if not self.notebook:
                plt.show(block=False)   # open the window once; later redraws stay in the background
            try:
                self.fig.canvas.manager.set_window_title(title)
            except Exception:
                pass
            self._draw()

    def _log(self, record):
        if self.log_path:
            record.update(title=self.title, elapsed=round(time.time() - self.t0, 1))
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def _draw(self):
        ax1, ax2 = self.ax1, self.ax2
        ax1.clear(); ax2.clear()
        if self.losses:
            # smoothed training loss
            k = 25
            sm = [sum(self.losses[max(0, i - k):i + 1]) / len(self.losses[max(0, i - k):i + 1])
                  for i in range(len(self.losses))]
            ax1.plot(self.steps, self.losses, color="#c9d3e0", lw=0.8, label="batch loss")
            ax1.plot(self.steps, sm, color="#2b5c8a", lw=2, label="smoothed")
        ax1.set_title("Training loss"); ax1.set_xlabel("step"); ax1.legend(loc="upper right")
        if self.eval_f1:
            ax2.plot(self.eval_steps, self.eval_f1, "o-", color="#c0392b", label="dev macro F1")
            ax2.plot(self.eval_steps, self.eval_acc, "s--", color="#7f8c8d", label="dev accuracy")
            best = max(self.eval_f1)
            ax2.axhline(best, color="#c0392b", lw=0.6, ls=":")
            ax2.set_title(f"Dev scores (best F1 = {best:.4f})")
        else:
            ax2.set_title("Dev scores (waiting for first evaluation)")
        ax2.set_xlabel("step"); ax2.set_ylim(0.5, 1.0); ax2.legend(loc="lower right")
        self.fig.suptitle(self.title)
        self.fig.tight_layout()
        if self.notebook:
            from IPython.display import display
            if self._handle is None:
                self._handle = display(self.fig, display_id=True)
            else:
                self._handle.update(self.fig)
        else:
            # draw + process window events without plt.pause(), which raises the window
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

    def step(self, step: int, loss: float, lr: float = None, redraw_every: int = 50):
        self.steps.append(step); self.losses.append(loss)
        self.bar.update(1)
        self.bar.set_postfix(loss=f"{loss:.3f}",
                             best_dev_f1=f"{max(self.eval_f1):.4f}" if self.eval_f1 else "-")
        if step % redraw_every == 0:
            self._log({"type": "step", "step": step, "loss": loss, "lr": lr,
                       "total": self.bar.total})
            if self.show:
                self._draw()

    def evaluation(self, step: int, acc: float, f1: float):
        self.eval_steps.append(step); self.eval_f1.append(f1); self.eval_acc.append(acc)
        self.bar.write(f"[{self.title}] step {step}: dev accuracy={acc:.4f}  dev macro F1={f1:.4f}")
        self._log({"type": "eval", "step": step, "dev_acc": acc, "dev_f1": f1})
        if self.show:
            self._draw()

    def message(self, text: str):
        self.bar.write(text)
        self._log({"type": "message", "text": text})

    def close(self, save_path: str = None):
        self.bar.close()
        if self.show:
            self._draw()
            if save_path:
                self.fig.savefig(save_path, dpi=150)
            if self.notebook:
                self.plt.close(self.fig)
        self._log({"type": "done"})


def grid_progress(total: int, title: str):
    """Simple progress bar for a hyper-parameter grid."""
    from tqdm.auto import tqdm
    return tqdm(total=total, desc=title, unit="config", dynamic_ncols=True)
