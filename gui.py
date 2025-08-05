from tkinter import ttk
import tkinter as tk
import pandas as pd
import os
from tkinter import filedialog
from tkinter import messagebox
import _pickle as pickle
from preprocessing import ReCIVA_log_preprocessor


class Application(tk.Frame):
    def __init__(self, root):
        tk.Frame.__init__(self, master=root)
        self.root = root
        self.tol_widget = None
        self.model_widget = None
        self.preprocessor = ReCIVA_log_preprocessor()

        self.grid(row=0, column=0, sticky=tk.NSEW)
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

    def run(self):
        #sv_ttk.use_dark_theme()
        self.create_main_window()
        self.root.protocol('WM_DELETE_WINDOW', lambda: self.confirm_exit())
        self.root.mainloop()

    def create_main_window(self):
        listbox_label = tk.Label(self, text="Log Files")
        listbox_label.grid(row=0, column=0, sticky=tk.NSEW)
        self.listbox = tk.Listbox(self)
        self.listbox.grid(row=1, column=0, rowspan=2, sticky=tk.NSEW)

        self.add_btn = ttk.Button(self, text='Add Log Files', command=lambda: self.add_file())
        self.add_btn.grid(row=3, column=0, sticky=tk.NSEW)

        self.process_btn = ttk.Button(self, text='Process Logs', command=lambda: self.process())
        self.process_btn.grid(row=4, column=0, sticky=tk.NSEW)

        control_frame = tk.Frame(self)
        self.threshold_widget = InputWidget(master=control_frame, label='Threshold: ', text='0.04')
        self.threshold_widget.grid(row=0, column=0, sticky=tk.EW)

        self.model_widget = FileWidget(master=control_frame, label='Model: ', path='tree_model.pkl')
        self.model_widget.grid(row=1, column=0, sticky=tk.NSEW)

        self.output_widget = FileWidget(master=control_frame, label='Output Directory: ', path='Output\\')
        self.output_widget.grid(row=2, column=0, sticky=tk.NSEW)
        control_frame.grid(row=3, rowspan=2, column=1, sticky=tk.NSEW)
        control_frame.rowconfigure((0, 1, 2), weight=0)
        control_frame.columnconfigure(0, weight=0)

        self.grid_rowconfigure((1, 2), weight=4)
        self.grid_rowconfigure((0, 3, 4), weight=0)
        self.grid_columnconfigure(0, weight=256)
        self.grid_columnconfigure(1, weight=0)


    def add_file(self):
        files = filedialog.askopenfilenames()
        if len(files) > 0:
            for file in files:
                self.listbox.insert(tk.END, file)

    def read_files(self):
        filenames = self.listbox.get(0, tk.END)
        samples_list = []
        for file in filenames:
            name, ext = os.path.splitext(file)
            logs_df = None
            if ext == '.csv':
                logs_df = pd.read_csv(file)
            elif ext == '.xlsx':
                logs_df = pd.read_excel(file, sheet_name=0)

            if logs_df is not None:
                sample = self.preprocessor.extract_features(logs_df, extra=True)
                sample['File'] = name
                samples_list.append(sample)

        return pd.DataFrame(samples_list).set_index('File')


    def process(self):
        samples_df = self.read_files()
        model = self.model_widget.load_model()
        scores = model.predict_proba(samples_df)
        self.write_results(samples_df, scores)
        messagebox.showinfo('Done!', f'{samples_df.shape[0]} files processed')

    def confirm_exit(self):
        self.root.destroy()

    def write_results(self, samples_df, scores):
        threshold = float(self.threshold_widget.text.get())

        out_dir = self.output_widget.file_text.get()
        out_path = os.path.join(out_dir, f'results-{threshold}.csv')

        predictions = pd.Series([''] * scores.shape[0])
        predictions[scores[:, 1] > threshold] = 'Bad'
        predictions[scores[:, 1] <= threshold] = 'Good'

        results_df = pd.DataFrame({'Prediction': predictions, 'Score': scores[:, 1]}, index=samples_df.index)
        results_df.to_csv(out_path)

class FileWidget(tk.Frame):
    def __init__(self, master=None, label=None, path="", filetypes=None, directory=False):
        tk.Frame.__init__(self, master=master)
        self.label = tk.Label(self, text=label)
        self.file_text = tk.Entry(self)
        self.file_text.insert(0, path)
        self.but = tk.Button(self, text='Select', command=self.open_file_dialog)
        self.directory = directory

        if filetypes is None:
            self.filetypes = [("All files", "*.*")]
        else:
            self.filetypes = filetypes

        self.label.grid(row=0, column=0, sticky=tk.NSEW)
        self.file_text.grid(row=0, column=1, sticky=tk.NSEW)
        self.but.grid(row=0, column=2, sticky=tk.NSEW)

        self.grid_rowconfigure(0, weight=1, uniform='bottom')
        self.grid_columnconfigure((0, 1, 2), weight=1, uniform='bottom')

    def open_file_dialog(self):
        if self.directory:
            file_path = filedialog.askdirectory()
        else:
            file_path = filedialog.askopenfilename(title="Select a File", filetypes=self.filetypes)
        self.file_text.delete(0, tk.END)
        self.file_text.insert(0, file_path)

    def load_model(self):
        model = None
        with open(self.file_text.get(), "rb") as file:
            model = pickle.load(file)
        return model

class InputWidget(tk.Frame):
    def __init__(self, master=None, label=None, text=""):
        tk.Frame.__init__(self, master=master)
        self.label = tk.Label(self, text=label)
        self.text = tk.Entry(self)
        self.text.insert(0, text)

        self.label.grid(row=0, column=0, sticky=tk.NSEW)
        self.text.grid(row=0, column=1, columnspan=2, sticky=tk.NSEW)

        self.grid_rowconfigure(0, weight=1, uniform='bottom')
        self.grid_columnconfigure((0, 1, 2), weight=1, uniform='bottom')