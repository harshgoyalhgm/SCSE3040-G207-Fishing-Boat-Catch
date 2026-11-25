import pandas as pd
from fishing_catch.pipeline import candidate_pipelines

def test_candidate_models_fit_small_data():
    X = pd.DataFrame({"trip_hours":[4,5,6,7,8,9],
                      "distance_from_shore_km":[10,11,12,13,14,15],
                      "crew":[3,4,4,5,5,6],
                      "wave_height_m":[1,1.2,1.1,1.5,1.4,1.6],
                      "water_temp_c":[26,27,26,28,29,28],
                      "net_length_m":[100,110,120,130,140,150],
                      "boat":["motorised"]*6, "harbour":["North Jetty"]*6})
    y = [100,120,130,160,170,190]
    models = candidate_pipelines(
        ["trip_hours","distance_from_shore_km","crew","wave_height_m","water_temp_c","net_length_m"],
        ["boat","harbour"])
    for model in models.values():
        model.fit(X, y)
        assert len(model.predict(X)) == len(y)
