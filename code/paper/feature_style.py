"""Names and colours of the accuracy heat map (fig_error_map.py)."""

FEATS = ["hermite", "mixture", "fourier", "cdf", "gaussmom", "wquant", "hell", "entropic"]
LABEL = {
    "hermite": "Hermite", "mixture": "Gaussian RBF", "fourier": "Fourier",
    "cdf": "smoothed CDF", "gaussmom": "standardized moments", "wquant": "L-moment",
    "hell": "square-root", "entropic": "local entropy",
}

INK = "#0b0b0b"
INK2 = "#52514e"

BLUE_RAMP = ["#eef5fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
