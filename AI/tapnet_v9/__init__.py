"""TapNet v9: peak-gated 400 Hz hybrid MLP+BiGRU tap classifier.

Modules
-------
data   : recording scan, PeakDetector port, window/context cache, splits, batching
model  : TapHybrid, Muon, training loop, evaluation / operating point
export : Unity .bytes export + NumPy reference forward + parity check
"""
__version__ = "9.0"
