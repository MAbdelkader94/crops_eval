"""The tests never use the real work folder.

On the cluster, argon/env.sh sets HLSEVAL_WORK, which overrides the work folder of every configuration,
also of the small configurations the tests write. It is removed here, for the tests and for the scripts
they start.
"""
import os

for name in ("HLSEVAL_WORK", "HLSEVAL_PRODUCT"):
    os.environ.pop(name, None)
