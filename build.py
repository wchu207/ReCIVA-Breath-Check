import PyInstaller.__main__
import os, shutil

if os.path.isdir('dist/BreathSampleCheck'):
    shutil.rmtree('dist/BreathSampleCheck')

PyInstaller.__main__.run([
    'main.py',
    '--windowed',
    '--exclude-module=PyQt5',
    '--name=BreathSampleCheck'
])
