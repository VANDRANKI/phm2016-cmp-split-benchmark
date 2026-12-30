"""The fixed set of models and their tuning inside the training part."""
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TUNED_MODELS = ["ridge", "random_forest", "gradient_boosting", "nearest_neighbors"]


def linear_model():
    """Least squares on standardized inputs."""
    return make_pipeline(StandardScaler(), LinearRegression())


def tuned_model(name, settings, random_state=None):
    """Return a grid search over the settings of a model, scored by mean squared error."""
    models = settings["models"]
    seed = models["random_state"] if random_state is None else random_state
    values = dict(models[name])
    if name == "ridge":
        estimator = make_pipeline(StandardScaler(), Ridge())
        grid = {"ridge__alpha": values["alpha"]}
    elif name == "nearest_neighbors":
        estimator = make_pipeline(StandardScaler(), KNeighborsRegressor())
        grid = {"kneighborsregressor__n_neighbors": values["n_neighbors"]}
    elif name == "random_forest":
        grid = {"min_samples_leaf": values.pop("min_samples_leaf")}
        estimator = RandomForestRegressor(**values, random_state=seed, n_jobs=1)
    elif name == "gradient_boosting":
        grid = {"learning_rate": values.pop("learning_rate")}
        estimator = GradientBoostingRegressor(**values, random_state=seed)
    else:
        raise ValueError(f"unknown model {name}")
    folds = KFold(models["tuning_folds"], shuffle=True, random_state=seed)
    return GridSearchCV(estimator, grid, cv=folds, scoring="neg_mean_squared_error")


def make_model(name, settings, random_state=None):
    if name == "linear":
        return linear_model()
    return tuned_model(name, settings, random_state)


def chosen_parameter(model):
    """Name and value of the tuned setting of a fitted grid search."""
    (name, value), = model.best_params_.items()
    return name.split("__")[-1], value
