"""Contingency tables."""

import numpy as np
import pandas as pd


def crosstab(x: pd.Series, y: pd.Series) -> pd.DataFrame:
    """Counts of each value of ``x`` (rows) for each value of ``y`` (columns), missing values being left out.

    Same result as :func:`pandas.crosstab`, about ten times faster on the small tables built for each feature.
    """
    if not x.index.equals(y.index):
        return pd.crosstab(x, y)
    rows, row_labels = pd.factorize(x, sort=True)
    columns, column_labels = pd.factorize(y, sort=True)
    observed = (rows >= 0) & (columns >= 0)
    shape = (len(row_labels), len(column_labels))
    counts = np.bincount(rows[observed] * shape[1] + columns[observed], minlength=shape[0] * shape[1]).reshape(shape)
    table = pd.DataFrame(counts.astype("int64"), index=row_labels, columns=column_labels)
    table.index.name = "row_0" if x.name is None else x.name
    table.columns.name = "col_0" if y.name is None else y.name
    # values only seen along with a missing one
    return table.loc[counts.any(axis=1), counts.any(axis=0)]
