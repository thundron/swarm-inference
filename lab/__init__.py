"""Layer-pipeline inference lab for TinyStories checkpoints.

Modules in this package import on hosts without NumPy. Array math is loaded
lazily (see :func:`lab.model.require_numpy`), so the registry, checkpoint
header parsing, KV geometry, and the summarizer run with the standard library
only.
"""

__all__ = ['model', 'worker', 'spec', 'migrate', 'prefix', 'runner', 'summarize']
