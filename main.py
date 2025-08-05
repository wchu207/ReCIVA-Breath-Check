from gui import Application
import tkinter as tk
from misc import parse_data, load_data, run, run_with_new_features
from models import tuneLinearModel, tuneTreeModel
from preprocessing import ReCIVA_log_preprocessor
import _pickle as pickle


def main():
    random_state = 55
    parse_data('data/H5_ConvertedToExcel', 'data/combined_H5_attributes_and_errors_WC.xlsx')
    df = load_data()
    print("Splitting data")
    X_train, y_train = df.drop('Bad sample', axis=1), df.loc[:, 'Bad sample']
    y_train = y_train.astype(bool)
    tuneTreeModel(X_train, y_train, random_state)
    #tuneLinearModel(X_train, y_train, random_state)
    #model = run(X_train, y_train, random_state)

    preprocessor = ReCIVA_log_preprocessor()
    with open("preprocessor.pkl", "wb") as file:
        pickle.dump(preprocessor, file)

    #run_with_new_features()
    '''
    root = tk.Tk()
    root.title('Breath Sample Check')
    root.geometry('900x600')
    app = Application(root)
    app.run()
    '''

if __name__ == '__main__':
    main()
