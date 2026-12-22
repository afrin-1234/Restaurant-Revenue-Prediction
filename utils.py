
import pandas as pd


def prepare_features(data):
    data = data.copy()

    # Convert opening date into useful numerical features
    dates = pd.to_datetime(
        data["Open Date"],
        format="%m/%d/%Y",
        errors="coerce"
    )

    data["Open_Year"] = dates.dt.year
    data["Open_Month"] = dates.dt.month
    data["Open_DayOfWeek"] = dates.dt.dayofweek

    # Remove unnecessary columns
    data.drop(
        columns=["Id", "Open Date", "revenue"],
        errors="ignore",
        inplace=True
    )

    return data
