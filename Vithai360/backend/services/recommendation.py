def get_recommendation(crop):

    row = df[
        df["crop"].str.lower() == crop.lower()
    ]

    if row.empty:
        return {
            "irrigation": "Not available",
            "fertilizer": "Not available",
            "duration": "Not available"
        }

    row = row.iloc[0]

    return {
        "irrigation": row["Irrigation"],
        "fertilizer": row["Fertilizer"],
        "duration": f"{row['Cultivation_Duration_Days']} days"
    }