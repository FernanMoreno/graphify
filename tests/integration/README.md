# Integration tests

This directory is reserved for tests that exercise a real external dependency
or process boundary. The current pipeline persists JSON and cache artifacts on
the filesystem and has no database, broker, or container-backed service, so
there is no justified Testcontainers scenario yet.

If a database, queue, object store, or other independently deployed dependency
is introduced, add a deterministic Testcontainers fixture and invoke it from
`scripts/composition-check.sh`.
