"""OpenCV vision; import Vision from this package to satisfy the core protocol."""


def __getattr__(name):
    # Keep crop preparation usable without importing the whole detector stack.
    if name == "Vision":
        from vision.detector import Vision
        return Vision
    raise AttributeError(name)


__all__ = ["Vision"]
