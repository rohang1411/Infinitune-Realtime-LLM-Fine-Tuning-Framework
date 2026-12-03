"""Data layer: sources -> detect -> normalize -> template/mask -> inspect -> split -> validate.

Every boundary has a schema, a version and a failure path (plan section 5.3). Rows that cannot be used go
to a dead-letter queue with a reason; nothing is dropped silently and nothing is guessed silently.
"""

from infinitune.data.dlq import DeadLetterQueue, RowError, TooManyBadRows  # noqa: F401
