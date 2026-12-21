#!/usr/bin/env bash
# 0.6B uses the same weighted training and evaluation with a larger micro-batch.
exec bash "$(dirname "$0")/run_weighted.sh" --small
