"""Pure-Python core of workflow generation (standard library only).

catalog -> prompt reference, spec (LLM output) -> compiler -> workflow JSON
-> validator -> repair.  Nothing in this package talks to the network.
"""
