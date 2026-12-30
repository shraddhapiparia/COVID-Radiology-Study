import numpy as np
import pandas as pd
import pytest

from src.modeling import split_data


@pytest.mark.parametrize(
    "strategy", ["group_shuffle", "group_kfold"]
)
def test_patient_groups_do_not_overlap(strategy):

    patients = np.repeat(np.arange(20), 3)

    df = pd.DataFrame({
        "patient_id": patients,
        "feature": np.arange(len(patients)),
        "covid_pos": patients % 2,
    })

    cfg = {
        "data": {"target_col": "covid_pos"},
        "splits": {
            "strategy": strategy,
            "group_col": "patient_id",
            "test_size": 0.2,
            "n_splits": 5,
            "random_state": 20,
        },
    }

    split = split_data(df, cfg, ["feature"])

    assert set(split.groups_train).isdisjoint(
        set(split.groups_test)
    )

    assert len(split.X_train) + len(split.X_test) == len(df)
