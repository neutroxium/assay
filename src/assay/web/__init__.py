"""The local web workbench behind ``assay serve`` (alias ``assay ui``).

``server`` is the loopback-only HTTP layer (Host / Origin / token checks, security headers, static files) and
``runner`` the single-worker job queue that runs the ``assay.cli`` commands with a one-model cache. Standard library
only; nothing is imported until ``assay serve`` runs.
"""
