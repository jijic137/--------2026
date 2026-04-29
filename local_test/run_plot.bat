@echo off
cd /d "%~dp0.."
if not exist "tf_events" (
    echo [ERROR] tf_events folder not found. Run training first.
    pause
    exit /b 1
)
python tools\plot_training.py --logdir tf_events --output local_test\output\training_curves.png %*
if %errorlevel% equ 0 (
    start "" local_test\output\training_curves.png
) else (
    pause
)
