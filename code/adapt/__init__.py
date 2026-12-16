"""Workspace adaptation, v0.

An agent is given a data workspace but not the questions it will be asked. This
package explores that workspace, synthesises its own verifiable practice tasks,
practises on them with the policy it is adapting, and distils what it learns into
two artifacts the evaluation harness can load: a workspace card (text appended to
the task message) and a skills file (functions preloaded into the interpreter).

Nothing in this package except `adapt/envs/<env>.py` knows which environment it
is running against, and nothing anywhere in it knows what the evaluation's
questions are.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
