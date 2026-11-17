"""A maximum that propagates NaN, for worst-deviation accumulators."""
import math as _math

def _mx(*vals):
    """Largest argument, or NaN if any argument is NaN."""
    best = -float('inf')
    for v in vals:
        try:
            if _math.isnan(v):
                return float('nan')
        except TypeError:
            return max(vals)
        if v > best:
            best = v
    return best
