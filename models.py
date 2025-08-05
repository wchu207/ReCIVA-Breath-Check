from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from lightgbm import LGBMClassifier

NUMERICAL_FEATURES = [
    'Flow rate upstream mean',
    'Flow rate upstream min',
    'Flow rate upstream max',
    'Flow rate upstream s.dev',
    'Flow rate upstream sum',
    'Flow upstream length count',
    'Flow upstream length mean',
    'Flow upstream length min',
    'Flow upstream length max',
    'Flow upstream length s.dev',
    'Flow rate downstream mean',
    'Flow rate downstream min',
    'Flow rate downstream max',
    'Flow rate downstream s.dev',
    'Flow rate downstream sum',
    'Flow downstream length count',
    'Flow downstream length mean',
    'Flow downstream length min',
    'Flow downstream length max',
    'Flow downstream length s.dev',
    'Upstream-downstream flow rate difference mean',
    'Upstream-downstream flow rate difference min',
    'Upstream-downstream flow rate difference max',
    'Upstream-downstream flow rate difference s.dev',
]

def num_to_bool(x):
    return x > 5

def makeLinearModel(random_state):
    imputer = SimpleImputer().set_output(transform='pandas')
    ct = ColumnTransformer([
        ('scaler', StandardScaler(), NUMERICAL_FEATURES)
    ], remainder='passthrough', verbose_feature_names_out=False)
    scaler = StandardScaler()
    basis = PolynomialFeatures()
    model = LogisticRegression(penalty='elasticnet', solver='saga', class_weight='balanced',
                               l1_ratio=0.5, C=0.25, random_state=random_state, max_iter=100000)
    # Linear: 0.75, 2
    # Linear, sparse: 0.5, 0.25
    # Linear, sparse with sum: 0.25, 0.25
    # Linear, with errors: 0.75, 1
    # Linear, sparser: 0.25, 0.25


    # Quadratic: 0.75, 2
    # Quadratic, sparse: 0.75, 0.5
    # Quadratic, with errors: 0.75, 0.5
    # Quadratic, sparser: 0.25, 1

    steps = [
        imputer,
        scaler,
        basis,
        model
    ]

    linear_pl = make_pipeline(*steps)
    return linear_pl

def tuneLinearModel(X, y, random_state):
    imputer = SimpleImputer().set_output(transform='pandas')
    scaler = StandardScaler()
    ct = ColumnTransformer([
        ('scaler', StandardScaler(), NUMERICAL_FEATURES),
    ], remainder='passthrough', verbose_feature_names_out=False)
    basis = PolynomialFeatures()
    model = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.05, random_state=random_state,
                               class_weight='balanced', max_iter=100000)
    param_grid = {
        'l1_ratio': [0.25, 0.5, 0.75],
        'C': [0.25, 0.5, 1, 2, 4]
    }

    search = GridSearchCV(model, param_grid, n_jobs=-1)
    steps = [
        imputer,
        scaler,
        basis,
        search
    ]

    pl = make_pipeline(*steps)
    pl.fit(X, y)
    print(pl.named_steps['gridsearchcv'].best_params_)


def makeTreeModel(random_state):
    model = LGBMClassifier(random_state=random_state, lambda_l1=0, lambda_l2=0, min_data_in_leaf=12, num_leaves=4, min_sum_hessian_in_leaf=0.25)
    return model

def tuneTreeModel(X, y, random_state):
    model = LGBMClassifier(random_state=random_state)
    param_grid = {
        'num_leaves': [4, 8, 12, 16],
        'min_data_in_leaf': [2, 4, 8, 12, 16],
        'lambda_l1': [0, 0.25, 0.5],
        'lambda_l2': [0, 0.25, 0.5],
        'min_sum_hessian_in_leaf': [4, 2, 1, 1/2, 1/4]
    }

    search = GridSearchCV(model, param_grid)
    search.fit(X, y)
    print(search.best_params_)