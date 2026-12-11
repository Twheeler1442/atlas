"""ATLAS: autonomous machine learning engineering system.

Package map (spec section 17.2, ``packages/`` lives here as ``atlas/``):

    contracts          typed schemas shared by every module
    metadata           SQLite metadata store and migrations
    coordinator        run/task state machines, plan validation, task queue, events
    data_engine        synthetic generator, ingestion, profiling, quality, leakage, splits
    feature_engine     declarative transform specs compiled into fold-safe pipelines
    experiment_engine  model adapters, trial execution, worker loop
    evaluation         metric definitions, uncertainty, comparison, protected holdout
    evidence           content-addressed artifacts, reproducibility, reports
"""

__version__ = "0.2.0"
