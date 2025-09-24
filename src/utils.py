# src/utils.py
import os

def save_plot(fig, fname, outdir='plots'):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, fname)
    fig.savefig(path, bbox_inches='tight')
    return path
