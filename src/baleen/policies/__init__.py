"""Deployment policies (Agent C): random, fixed ranking, greedy, eps-greedy, UCB, Thompson.

Policies never hold an environment or episode handle: the runner calls
``begin_run -> (begin_question -> select/observe ...)* -> end_run``. They never read answer
text; feedback is used only through acceptance, credited reward and the duplicate flag.
"""
