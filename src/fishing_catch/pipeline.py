from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor

def make_preprocessor(numeric, categorical):
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])

def candidate_pipelines(numeric, categorical, random_state=42):
    models = {
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                               random_state=random_state, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2,
                                           random_state=random_state, n_jobs=-1),
        "gradient_boosting": HistGradientBoostingRegressor(max_iter=200,
                                                           random_state=random_state),
    }
    return {name: Pipeline([("preprocess", make_preprocessor(numeric, categorical)),
                            ("model", model)])
            for name, model in models.items()}
