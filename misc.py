import pandas as pd
from preprocessing import ReCIVA_log_preprocessor
from models import makeTreeModel  # , makeLinearModel, tuneLinearModel, tuneTreeModel, makeLinearModel
from sklearn.model_selection import cross_val_predict
from model_evaluation import show_confusion_matrix, show_roc_curve
import _pickle as pickle
from tqdm import tqdm
import os
import sweetviz as sv



def transform_data(save=False):
    preprocessor = ReCIVA_log_preprocessor()
    good_samples_path = os.path.join(os.getcwd(), 'data', 'train', 'good')
    bad_samples_path = os.path.join(os.getcwd(), 'data', 'train', 'bad')

    good_files = os.listdir(good_samples_path)
    bad_files = os.listdir(bad_samples_path)

    samples = []

    for file in tqdm(good_files):
        sample_df = pd.read_excel(os.path.join(good_samples_path, file), sheet_name='Sheet1')
        sample = preprocessor.extract_features(sample_df)
        sample['File'] = file
        sample['Bad sample'] = 0
        samples.append(sample)

    for file in tqdm(bad_files):
        sample_df = pd.read_excel(os.path.join(bad_samples_path, file), sheet_name='Sheet1')
        sample = preprocessor.extract_features(sample_df)
        sample['File'] = file
        sample['Bad sample'] = 1
        samples.append(sample)

    out_df = pd.DataFrame(samples)
    out_df.set_index('File', inplace=True)

    if save:
        out_df.to_csv(os.path.join('results', 'transformed_data.csv'), index_label='File')
    return out_df


def parse_data(root, attrs):
    preprocessor = ReCIVA_log_preprocessor()
    attrs_df = pd.read_excel(attrs, sheet_name='SummaryTable', index_col='FileName')
    error_cols = ['Error Pressure sensor self test failed (R433)', 'Error Pressure sensor self-test failed',
                  'Error Unable to communicate with breath sampler (R101)', 'Error Unable to communicate with headset',
                  'Warning Left/Right sampling pump flowrate high', 'Warning Left/Right sampling pump flowrate low',
                  'Warning Sampling flow inconsistency (downstream >> upstream) (R581)',
                  'Warning Sampling pump exceeding target flow rate (flow high) (R575)',
                  'Warning flow rate inconsistency downstream >> upstream',
                  'Warning flow rate inconsistency upstream >> downstream']
    entries = []
    for file in tqdm(os.listdir(root)):
        path = os.path.join(root, file)
        if path.endswith('_Data.xlsx'):
            name = file[:file.find('_Data.xlsx')]
            if name in attrs_df.index:
                designation = attrs_df.loc[name, 'SAMPLE DESIGNATION']
                sample_df = pd.read_excel(path, sheet_name=0)
                sample = preprocessor.extract_features(sample_df, extra=True)
                sample['File'] = file
                '''
                for error in error_cols:
                    sample[error] = attrs_df.loc[name, error] > 1
                '''
                if designation == 'b' or designation == 'b2':
                    sample['Bad sample'] = 1
                    entries.append(sample)
                elif designation == 'g':
                    sample['Bad sample'] = 0
                    entries.append(sample)
            else:
                print("Error, could not find", name)
    pd.DataFrame(entries).set_index('File').to_csv('data/transformed_data.csv', index_label='File')


def load_data():
    return pd.read_csv(os.path.join('data', 'transformed_data.csv'), index_col='File')


def run_with_new_features():
    random_state = 55
    df = load_data()
    X_train, y_train = df.drop('Bad sample', axis=1), df.loc[:, 'Bad sample']

    y_train = y_train.astype(bool)

    df_train = X_train.copy()
    df_train['Bad sample'] = y_train.to_numpy().tolist()
    analyze = sv.analyze(df_train, target_feat='Bad sample')
    analyze.show_html('sv_summary.html')

    run(X_train, y_train, random_state)


def save_results(y_train, y_pred, threshold):
    pd.DataFrame({'Bad Sample': y_train, 'Prediction': y_pred}, index=y_train.index).to_csv(
        f'results/results-at-{threshold}.csv')


def run(X_train, y_train, random_state):
    lr = makeTreeModel(random_state=random_state)
    scores = cross_val_predict(lr, X_train, y_train, method='predict_proba', n_jobs=-1)
    show_confusion_matrix(y_train, scores, 0.04)
    show_roc_curve(y_train, scores, save=True)
    save_results(y_train, scores[:, 1] > 0.04, 0.04)

    lr.fit(X_train, y_train)
    lr.threshold_95 = 0.05
    lr.threshold_90 = 0.01
    with open("tree_model.pkl", "wb") as file:
        pickle.dump(lr, file)

    '''
    feat_names = lr[:-1].get_feature_names_out()
    feat_coefs = lr.named_steps['logisticregression'].coef_

    contribs = {}
    for i in range(len(feat_names)):
        contribs[feat_names[i]] = feat_coefs[0][i]

    print(sorted(contribs.items(), key=lambda p: -abs(p[1])))
    print(len(contribs.items()))
    print(len([x for x in contribs.items() if abs(x[1]) > 0]))
    pd.DataFrame(contribs.items(), columns=['Feature', 'Coefficient']).sort_values(by='Coefficient',
                                                                                   key=lambda col: col.abs(),
                                                                                   ascending=False).to_csv('results/coefficients.csv', index=False)
    '''

    return lr

