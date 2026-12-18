# Contract tests

This directory is reserved for Pact tests if Graphify gains independently
evolving API or message consumers and providers. The current product is a
single in-process Python package, so adding Pact here would not test a real
consumer/provider boundary.

When that boundary exists, add non-interactive provider and consumer commands
to `scripts/composition-check.sh` and keep the Pact files scoped to the actual
wire contract.
